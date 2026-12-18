"""W4A16 MoE on the AWQ GEMM layout, one scale and zero point per 128 inputs."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["routes"])
def _project(X, Q, Z, S, Weights, Ids, Sorted, Experts, Padded, Y, routes,
             K: tl.constexpr, N: tl.constexpr, TOP_K: tl.constexpr,
             DOWN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    m = pid // (N // BN)
    n = pid % (N // BN)
    if Sorted is None:
        row = tl.where(tl.arange(0, BM) == 0, m, routes)
        expert = tl.load(Ids + m).to(tl.int64)
    else:
        if m * BM >= tl.load(Padded):
            return
        row = tl.load(Sorted + m * BM + tl.arange(0, BM))
        expert = tl.load(Experts + m).to(tl.int64)

    row = row.to(tl.int64)
    src = row if DOWN else row // TOP_K
    col = n * BN + tl.arange(0, BN)
    word = n * (BN // 8) + tl.arange(0, BN // 8)
    lane = tl.arange(0, 8)
    # GEMM interleaves the first four nibbles with the last four.
    shift = (lane % 2) * 16 + (lane // 2) * 4
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // 128):
        k = i * 128 + tl.arange(0, 128)
        group = expert * (K // 128) + i
        q = tl.load(Q + (expert * K + k[:, None]) * (N // 8) + word[None, :])
        z = tl.load(Z + group * (N // 8) + word)
        s = tl.load(S + group * N + col)
        codes = tl.reshape((q[:, :, None] >> shift[None, None, :]) & 15, (128, BN))
        zeros = tl.reshape((z[:, None] >> shift[None, :]) & 15, (BN,))
        w = ((codes - zeros[None, :]) * s[None, :]).to(tl.float16).to(X.dtype.element_ty)
        a = tl.load(X + src[:, None] * K + k[None, :], row[:, None] < routes, 0.)
        acc += tl.dot(a, w)
    if DOWN:
        acc *= tl.load(Weights + row, row < routes, 0.)[:, None]
    tl.store(Y + row[:, None] * N + col[None, :], acc, row[:, None] < routes)


def awq_experts(x, weights, ids, banks, is_prefill):
    from freetoken.kernel import moe_sum_reduce_triton
    from freetoken.layers import gated_act_and_mul
    from freetoken.moe.fused import moe_align_block_size

    ids, weights = ids.contiguous(), weights.contiguous()
    tokens, top_k = ids.shape
    routes = ids.numel()
    mid = banks["down"].shape[1]
    bm = 16
    if not is_prefill:
        order = (None, None, None)
        blocks = routes
    else:
        order = moe_align_block_size(ids, bm, banks["gate_up"].shape[0])
        blocks = triton.cdiv(order[0].numel(), bm)

    def project(role, a, n):
        y = x.new_empty((tokens, top_k, n))
        bn = 64 if is_prefill else 32
        _project[(blocks * (n // bn),)](
            a, banks[role], banks[role + "_zero"], banks[role + "_scale"],
            weights, ids, *order, y, routes, a.shape[-1], n, top_k, role == "down", bm, bn,
        )
        return y

    gate_up = project("gate_up", x.contiguous(), 2 * mid)
    act = x.new_empty((routes, mid))
    gated_act_and_mul("silu", gate_up.view(routes, 2 * mid), act)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    moe_sum_reduce_triton(project("down", act, x.shape[1]), out)
    return out
