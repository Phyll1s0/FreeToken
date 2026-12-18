from types import SimpleNamespace

import torch

from freetoken.kernel import jit


def pack_head(layer, max_rows):
    from freetoken.layers.embedding import ParallelLMHead
    from freetoken.layers.quantization.linear.unquantized import UnquantizedLinearMethod

    # A larger decode batch would need multiple passes over the packed weight.
    tiles_per_warp = (1, 2, 4)
    if (max_rows > 16 * tiles_per_warp[-1] or not isinstance(layer, ParallelLMHead)
            or layer.tp_size != 1 or layer.tied_embedding is not None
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
    pack, expand, *projects = jit.load("bf16_head.cu", [
        f"pack_head_rows<{n},{k}>", f"expand_head<{n},{k}>",
        *(f"row_logits<{n},{k},{t}>" for t in tiles_per_warp),
    ])
    rows = w.new_empty((1, n * k // 256 * 97), dtype=torch.int32)
    # Count overflow words without reserving a worst-case correction table.
    encode = jit.host().pack_head_rows_bind(pack, n, k)
    extra = rows.new_empty(0)
    used = rows.new_zeros(1)
    encode(w, rows, extra, used)
    size = used.item()
    if rows.nbytes + size * extra.element_size() >= w.nbytes:
        return None
    if size:
        extra = rows.new_empty(size)
        encode(w, rows, extra, used.zero_())
        if used.item() != size:
            return None
    runs = [jit.host().row_logits_bind(h, n, k, t) for h, t in zip(projects, tiles_per_warp)]
    restore = jit.host().expand_head_bind(expand, n, k)
    layer.head_rows, layer.head_extra = rows, extra
    del layer.weight

    def logits(head, x):
        if x.shape[-1] != k:
            raise ValueError("LM head input has the wrong hidden dimension")
        # The CUDA projection loads BF16 pairs. A contiguous slice can start on an odd element.
        if (x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 4
                or x.numel() // k > 16 * tiles_per_warp[-1]):
            weight = torch.empty((n, k), device=x.device, dtype=torch.bfloat16)
            restore(head.head_rows, head.head_extra, weight)
            return head.quant_method.apply(SimpleNamespace(weight=weight, bias=None), x)
        flat = x.view(-1, k)
        out = x.new_empty((flat.shape[0], n))
        if flat.shape[0]:
            # Select the smallest warp tile covering all rows.
            i = ((flat.shape[0] - 1) // 16).bit_length()
            if i:
                # Group the four BF16 pairs consumed by a lane into one aligned vector.
                flat = flat.view(-1, k // 32, 4, 4, 2).permute(1, 0, 3, 2, 4).contiguous().view(-1, k)
            runs[i](head.head_rows, head.head_extra, flat, out)
        return out.view(*x.shape[:-1], n)

    return logits
