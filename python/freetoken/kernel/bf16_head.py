import torch

from freetoken.kernel import jit


def pack_head(layer):
    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.layers.quantization.linear.unquantized import UnquantizedLinearMethod

    if (not isinstance(layer, ParallelLMHead) or layer.tp_size != 1 or layer.tied_embedding is not None
            or layer.kept_rows is not None or layer.bias is not None
            or not isinstance(layer.quant_method, UnquantizedLinearMethod)):
        return None
    w = layer.weight
    if (not w.is_cuda or torch.version.hip or torch.cuda.get_device_capability(w.device)[0] < 8
            or w.dtype != torch.bfloat16 or not w.is_contiguous()):
        return None
    n, k = w.shape
    if n % 32 or k % 32 or n * k >= 2**31:
        return None
    # Reorder eight vocabulary rows into the sequence of BF16 pairs consumed by each lane.
    tiles = w.view(n // 8, 8, k // 32, 2, 2, 4, 2).permute(0, 2, 1, 5, 3, 4, 6)
    count = n * k // 64
    pack, project = jit.load("bf16_head.cu", [f"pack_head_rows<{count},64>", f"row_logits<{n},{k}>"])
    rows = w.new_empty((1, n * k // 256 * 97), dtype=torch.int32)
    extra = rows.new_empty(n * k // 8)
    used = rows.new_zeros(1)
    jit.host().pack_head_rows_bind(pack, count, 64)(tiles.reshape(1, count, 64), rows, extra, used)
    extra = extra[:used.item()].clone()
    run = jit.host().row_logits_bind(project, n, k)

    def logits(x):
        out = x.new_empty((1, n))
        run(rows, extra, x.contiguous(), out)
        return out

    return logits
