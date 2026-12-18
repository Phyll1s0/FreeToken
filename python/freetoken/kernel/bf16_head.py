from ctypes import c_int64, c_void_p
from types import SimpleNamespace

import torch

from freetoken.kernel import jit


def _launch(kernel, blocks, *tensors, size=None):
    from cuda.bindings import driver

    stream = torch.cuda.current_stream(tensors[0].device)
    if any(t.device != stream.device or not t.is_contiguous() for t in tensors):
        raise ValueError("packed LM head kernels need contiguous tensors on one CUDA device")
    values, types = tuple(t.data_ptr() for t in tensors), (c_void_p,) * len(tensors)
    if size is not None:
        values, types = (*values, size), (*types, c_int64)
    status, = driver.cuLaunchKernel(kernel, blocks, 1, 1, 128, 1, 1, 0, stream.cuda_stream, (values, types), 0)
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"packed LM head kernel launch failed: {status}")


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
    blocks = n * k // 1024
    extra = rows.new_empty(0)
    used = rows.new_zeros(1)
    _launch(pack, blocks, w, rows, extra, used, size=0)
    size = used.item()
    if rows.nbytes + size * extra.element_size() >= w.nbytes:
        return None
    if size:
        extra = rows.new_empty(size)
        _launch(pack, blocks, w, rows, extra, used.zero_(), size=size)
        if used.item() != size:
            return None
    layer.head_rows, layer.head_extra = rows, extra
    del layer.weight

    def logits(head, x):
        if x.shape[-1] != k:
            raise ValueError("LM head input has the wrong hidden dimension")
        rows, extra = head.head_rows, head.head_extra
        if (rows.dtype != torch.int32 or rows.shape != (1, n * k // 256 * 97) or rows.data_ptr() % 8
                or extra.dtype != torch.int32 or extra.shape != (size,)):
            raise ValueError("invalid packed LM head storage")
        # The CUDA projection loads BF16 pairs. A contiguous slice can start on an odd element.
        if (x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 4
                or x.numel() // k > 16 * tiles_per_warp[-1]):
            weight = torch.empty((n, k), device=x.device, dtype=torch.bfloat16)
            _launch(expand, blocks, rows, extra, weight)
            return head.quant_method.apply(SimpleNamespace(weight=weight, bias=None), x)
        flat = x.view(-1, k)
        out = x.new_empty((flat.shape[0], n))
        if flat.shape[0]:
            # Select the smallest warp tile covering all rows.
            i = ((flat.shape[0] - 1) // 16).bit_length()
            if i:
                # Group the four BF16 pairs consumed by a lane into one aligned vector.
                flat = flat.view(-1, k // 32, 4, 4, 2).permute(1, 0, 3, 2, 4).contiguous().view(-1, k)
            tiles = tiles_per_warp[i]
            _launch(projects[i], (n // 32 + tiles - 1) // tiles, rows, extra, flat, out, size=flat.shape[0])
        return out.view(*x.shape[:-1], n)

    return logits
