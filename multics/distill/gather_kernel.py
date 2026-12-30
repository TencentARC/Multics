import triton
import triton.language as tl


@triton.jit
def _gather(table, indices, out, count, D: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    idx = tl.load(indices + row)
    slot = (idx >> 24) * 2
    offset = (idx & 0xFFFFFF) * D
    for field in tl.static_range(2):
        ptr = tl.load(table + slot + field).to(tl.pointer_type(tl.bfloat16))
        val = tl.load(ptr + offset + col, mask=col < D, other=0.0)
        tl.store(out + (field * count + row) * D + col, val, mask=col < D)


def gather_kv(table, indices, out):
    count, dim = out.shape[1:]
    if count:
        _gather[(count, triton.cdiv(dim, 1024))](table, indices, out, count, dim, 1024)
