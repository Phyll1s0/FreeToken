#include <freetoken/device.cuh>

// A warp encodes an 8 x 32 tile. Each lane takes four BF16 pairs in MMA order.
// Store 12 bits per value in two planes and one 32-bit header per tile.
using Word = unsigned;
using Bits = unsigned short;
constexpr Word base = 108u << 7;
constexpr Word full = 0xffffffffu;

template <int N, int K>
__global__ void pack_head_rows(const Bits *input, Word *rows, Word *extra, Word *used, int64_t capacity) {
  constexpr Word tiles = N * K / 256;
  const Word tile = blockIdx.x * 4 + threadIdx.x / 32;
  const Word lane = threadIdx.x % 32;
  const Word row = tile / (K / 32) * 8 + lane / 4;
  const Word col = tile % (K / 32) * 32 + lane % 4 * 2;
  const Bits *values = input + row * K + col;
  Word code[8], mask = 0, count = 0, first = full, last = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const Word v = values[i / 2 * 8 + i % 2], m = (v - base) & 2047;
    code[i] = m | ((v & 0x8000) >> 4);
    const Word fix = ((v & 0x7fff) ^ (m + base)) >> 11;
    if (fix) {
      mask |= fix << (4 * i);
      const Word item = (fix << 8) | (lane * 8 + i);
      first = min(first, item);
      last = max(last, item);
      ++count;
    }
  }
  const Word index = tile * 32 + lane;
  reinterpret_cast<uint2 *>(rows)[index] = make_uint2(
      code[0] | (code[1] << 16) | ((code[4] & 15) << 12) | ((code[5] & 15) << 28),
      code[2] | (code[3] << 16) | ((code[6] & 15) << 12) | ((code[7] & 15) << 28));
  rows[tiles * 64 + index] = (code[4] >> 4) | ((code[5] >> 4) << 8) | ((code[6] >> 4) << 16) | ((code[7] >> 4) << 24);

  // Each inline correction contains an 8-bit position and a 4-bit XOR mask.
  count = __reduce_add_sync(full, count);
  Word header = 0;
  if (count > 2) {
    Word offset = lane == 0 ? atomicAdd(used, 32u) : 0;
    offset = __shfl_sync(full, offset, 0);
    if (offset + lane < capacity) extra[offset + lane] = mask;
    header = 0x80000000u | offset;
  } else if (count) {
    first = __reduce_min_sync(full, first);
    last = __reduce_max_sync(full, last);
    header = count == 1 ? first : first | (last << 12);
  }
  if (lane == 0) rows[tiles * 96 + tile] = header;
}

__device__ __forceinline__ Word fix_for_lane(Word item, Word lane) {
  return ((item >> 3) & 31) == lane ? ((item >> 8) & 15) << ((item & 7) * 4) : 0;
}

__device__ __forceinline__ Word pair_bits(Word code, Word fix) {
  const Word magnitude = (code & 0x07ff07ffu) + base * 0x10001u;
  const Word sign = (code & 0x08000800u) << 4;
  return (magnitude | sign) ^ ((fix & 15) << 11) ^ ((fix & 240) << 23);
}

__device__ __forceinline__ Word high_pair(Word code, Word high) {
  return ((code >> 12) & 0x000f000fu) | ((high & 255) << 4) | (((high >> 8) & 255) << 20);
}

__device__ __forceinline__ uint4 read_tile(const Word *row, const Word *extra, Word tiles, Word tile) {
  const Word lane = threadIdx.x % 32, i = tile * 32 + lane;
  const uint2 packed = reinterpret_cast<const uint2 *>(row)[i];
  const Word high = row[tiles * 64 + i];
  const Word header = row[tiles * 96 + tile];
  Word mask = 0;
  if (header) {
    mask = header >> 31 ? extra[(header & 0x7fffffffu) + lane]
                        : fix_for_lane(header, lane) | fix_for_lane(header >> 12, lane);
  }
  return make_uint4(pair_bits(packed.x, mask), pair_bits(packed.y, mask >> 8),
                    pair_bits(high_pair(packed.x, high), mask >> 16),
                    pair_bits(high_pair(packed.y, high >> 16), mask >> 24));
}

// Restore ordinary rows only when the input cannot use BF16 tensor cores.
template <int N, int K>
__global__ void expand_head(const Word *rows, const Word *extra, Word *out) {
  const Word tile = blockIdx.x * 4 + threadIdx.x / 32;
  const Word lane = threadIdx.x % 32;
  const uint4 w = read_tile(rows, extra, N * K / 256, tile);
  const Word row = tile / (K / 32) * 8 + lane / 4;
  Word *p = out + row * (K / 2) + tile % (K / 32) * 16 + lane % 4;
  p[0] = w.x;
  p[4] = w.y;
  p[8] = w.z;
  p[12] = w.w;
}

// A warp computes a square array of 16 x 8 fragments, reusing both operands.
template <int N, int K, int Tiles>
__global__ void row_logits(const Word *rows, const Word *extra, const Word *x, Word *out, int64_t m) {
  const Word lane = threadIdx.x % 32, col = lane % 4;
  const Word group = (blockIdx.x * 4 + threadIdx.x / 32) * Tiles;
  if (group >= N / 8) return;
  float4 acc[Tiles][Tiles] = {};
#pragma unroll (Tiles == 1 ? 4 : 2)
  for (int j = 0; j < K / 32; ++j) {
    uint4 weight[Tiles];
#pragma unroll
    for (int g = 0; g < Tiles; ++g)
      weight[g] = read_tile(rows, extra, N * K / 256, (group + g) * (K / 32) + j);
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
      const int row = lane / 4 + 16 * t;
      auto load = [&](int i) {
        i = i < m ? i : 0;
        if constexpr (Tiles > 1)
          return reinterpret_cast<const uint4 *>(x)[(size_t(j) * m + i) * 4 + col];
        const Word *p = x + size_t(i) * (K / 2) + j * 16 + col;
        return make_uint4(p[0], p[4], p[8], p[12]);
      };
      const uint4 a = load(row), b = load(row + 8);
#pragma unroll
      for (int g = 0; g < Tiles; ++g) {
        auto mma = [&](Word a0, Word b0, Word a1, Word b1, Word w0, Word w1) {
          float4 &v = acc[t][g];
          asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
              : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w)
              : "r"(a0), "r"(b0), "r"(a1), "r"(b1), "r"(w0), "r"(w1));
        };
        const uint4 w = weight[g];
        mma(a.x, b.x, a.y, b.y, w.x, w.y);
        mma(a.z, b.z, a.w, b.w, w.z, w.w);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
#pragma unroll
    for (int g = 0; g < Tiles; ++g) {
      auto store = [&](int row, float lo, float hi) {
        if (row >= m) return;
        Word pair;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(hi), "f"(lo));
        out[size_t(row) * (N / 2) + (group + g) * 4 + col] = pair;
      };
      const float4 v = acc[t][g];
      const int row = lane / 4 + 16 * t;
      store(row, v.x, v.y);
      store(row + 8, v.z, v.w);
    }
  }
}
