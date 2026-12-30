"""Fused BF16 gather. Source pointers belong to one live stream."""

import numpy as np
import torch


def sources(layer):
    return [*layer["agent_caches"], *layer["local_hubs"], layer["global_hub"]]


def prepare_tables(stream):
    layers = [sources(layer) for layer in stream.kv]
    arrays = [[s[key] for s in group for key in ("k", "v")] for group in layers]
    first = arrays[0][0]
    if first.size(0) != 1 or first.dtype != torch.bfloat16:
        raise ValueError("Fused gather requires one BF16 scene")
    if not all(
        a.is_contiguous()
        and a.shape[2:] == first.shape[2:]
        and a.device == first.device
        and a.dtype == first.dtype
        and a.size(0) == 1
        for group in arrays
        for a in group
    ):
        raise ValueError("Expected contiguous KV caches with identical head layout")
    ptrs = torch.tensor(
        [[a.data_ptr() for a in group] for group in arrays],
        device=first.device,
        dtype=torch.long,
    )
    for layer, table in zip(stream.kv, ptrs, strict=True):
        layer["gather_table"] = table
    stream.gather_sizes = [s["k"].shape[1] for s in layers[0]]
    if not all(
        [s["k"].shape[1] for s in group] == stream.gather_sizes
        and all(s["k"].shape == s["v"].shape for s in group)
        for group in layers
    ):
        raise ValueError("Inconsistent KV capacity across layers")


def pack_layout(plan, direct, sizes):
    # Alias current-player views to real cache slots. A contiguous subrange of
    # an already packed sequence can share storage, including across queries.
    current = (plan.hist - plan.F) * plan.L
    entries = [
        e
        for layout in (plan.agent[direct], *plan.local, plan.global_plan)
        for e in (layout or [])
        if e.spans
    ]

    def resolve(e):
        for src, lo, hi in e.spans:
            if src >= len(sizes):
                src -= len(sizes)
                lo, hi = lo + current, hi + current
            if not (0 <= src < len(sizes) and 0 <= lo < hi <= sizes[src]):
                raise ValueError("KV span outside the allocated cache")
            yield src, lo, hi

    pieces = []
    lookup = {}
    starts = {}
    total = 0
    for e in sorted(entries, key=lambda e: -sum(hi - lo for _, lo, hi in e.spans)):
        spans = list(resolve(e))
        if len(spans) == 1:
            lookup[id(e)] = spans[0]
            continue
        seq = np.concatenate(
            [np.arange(lo, hi, dtype=np.int32) + (src << 24) for src, lo, hi in spans]
        )
        n = len(seq)
        hit = None
        for base, prev in starts.get(spans[0][0], ()):
            offset = int(seq[0]) - int(prev[0])
            if 0 <= offset <= len(prev) - n and np.array_equal(
                seq, prev[offset : offset + n]
            ):
                hit = base + offset
                break
        if hit is None:
            hit = total
            starts.setdefault(spans[0][0], []).append((total, seq))
            pieces.append(seq)
            total += n
        lookup[id(e)] = (None, hit, hit + n)
    return lookup, np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int32)


def prepare_gather(stream, plan):
    if len(stream.gather_sizes) >= 128 or max(stream.gather_sizes) >= 1 << 24:
        raise ValueError("Packed KV index overflow")
    from .gather_kernel import gather_kv

    plan.gathers = {}
    example = stream.kv[0]["global_hub"]["k"]
    dim = example.shape[-2] * example.shape[-1]
    for direct in plan.agent:
        lookup, seq = pack_layout(plan, direct, stream.gather_sizes)
        indices = torch.from_numpy(seq).to(example.device)
        scratch = example.new_empty((2, len(seq), dim))
        plan.gathers[direct] = (lookup, indices, scratch, gather_kv)
