"""Per-block visibility for a single world, one player or spatial shard per GPU.

Only inference_blocks owns these fresh caches. Index tensors are host-side counters
in this path: _rolling_cache_append reads them in Python, never in a GPU kernel.
"""

from dataclasses import dataclass

import torch


def prepare_cursors(stream):
    for layer in stream.kv:
        for cache in (
            *layer["agent_caches"],
            *layer["local_hubs"],
            layer["global_hub"],
            layer["action_temporal"],
            layer["action_keyboard"],
        ):
            for field in ("global_end_index", "local_end_index"):
                cache[field] = torch.zeros(1, dtype=torch.long, device="cpu")


@dataclass
class Query:
    # (source index, first token, end token) in the original SDPA key order
    spans: list
    mask: torch.Tensor | None
    size: int


def _layout(parts, widths, per_frame, device, compact):
    # Each column in visible is one key *frame* of one source. Tokens within
    # it share visibility. Query frames can have different left window edges.
    frames = parts[0][1].shape[0]
    if not compact:
        spans = [(src, 0, m.shape[1] * widths[src]) for src, m in parts]
        visible = torch.cat(
            [m.repeat_interleave(widths[src], 1) for src, m in parts], 1
        )
        mask = visible.to(device).repeat_interleave(per_frame, 0)
        return [Query(spans, mask, frames * per_frame)]
    result = []
    for t in range(frames):
        spans = []
        for src, m in parts:
            width = widths[src]
            for j, allowed in enumerate(m[t].tolist()):
                if allowed:
                    if spans and spans[-1][0] == src and spans[-1][2] == j * width:
                        spans[-1] = (src, spans[-1][1], (j + 1) * width)
                    else:
                        spans.append((src, j * width, (j + 1) * width))
        if result and spans == result[-1].spans:
            result[-1].size += per_frame
        else:
            result.append(Query(spans, None, per_frame))
    return result


class BlockPlan:
    def __init__(self, stream, cond, parallel, compact):
        layer = stream.kv[0]
        if (
            parallel is None
            or cond.membership is None
            or layer["hier_no_local_hub"]
            or not layer["num_global_hub_tokens"]
            or stream.pipe.dit.training
            or torch.is_grad_enabled()
        ):
            raise ValueError(
                "Planned attention requires eval, membership and local/global hubs"
            )
        p = parallel.player
        P = parallel.players
        N = layer["num_groups"]
        KL = layer["num_local_hub_tokens"]
        KG = layer["num_global_hub_tokens"]
        L = stream.tokens_per_frame // P
        if L % parallel.shards:
            raise ValueError("Unequal spatial shards in attention plan")
        # Q is local. AllGather already restored the full width of every cached K/V.
        self.local_L = L // parallel.shards
        F = stream.block_size
        W = stream.pipe.local_attn_size
        end = stream.start + F
        if (
            stream.start % F
            or cond.group_start % F
            or len(cond.membership) != end - cond.group_start
        ):
            raise ValueError("Expected aligned, complete group history")
        hist = min(end, W + F)
        device = stream.anchor.device
        mem = cond.membership[-hist:].to("cpu", torch.bool)
        go = cond.global_only[-hist:].to("cpu", torch.bool)
        active = cond.active[-hist:].to("cpu", torch.bool)
        if (
            mem.shape != (hist, N, P)
            or active.shape != (hist, N)
            or go.shape != (hist, P)
        ):
            raise ValueError("Incorrect membership window")
        if not all(torch.equal(a[-F:], a[-1:].expand_as(a[-F:])) for a in (mem, go)):
            raise ValueError("Membership must be constant within the block")
        self.active = cond.active[-F:].to(device=device, dtype=torch.bool)
        self.hist = hist
        self.L, self.KL, self.KG, self.F, self.N = L, KL, KG, F, N
        self.active_slots = active[-F:].any(0).tolist()
        # No future block is present. Every key in the current block is causal.
        mask = torch.arange(hist)[None, :] > torch.arange(hist - F, hist)[:, None] - W
        glob = P + N
        current = glob + 1
        widths = [L] * P + [KL] * N + [KG] + [L] * P

        def plan(parts, n):
            return _layout(parts, widths, n, device, compact)

        self.agent = {}
        for direct in {
            bool(getattr(block, "hier_direct_enabled", False))
            for block in stream.pipe.dit.blocks
        }:
            parts = [(p, mask)]
            if direct:
                for j in range(P):
                    if j != p:
                        shared = (mem[-F:, :, p] & mem[-F:, :, j]).any(-1)
                        parts.append((current + j, shared[:, None].expand(F, F)))
            for i in range(N):
                parts.append((P + i, mask & mem[-F:, i, p, None] & active[None, :, i]))
            parts.append((glob, mask & go[-F:, p, None]))
            self.agent[direct] = plan(parts, self.local_L)
        self.local = []
        for i in range(N):
            if not self.active_slots[i]:
                self.local.append(None)
                continue
            live = mask & active[-F:, i, None]
            parts = [(j, live & mem[-F:, i, j, None]) for j in range(P)]
            parts.extend([(P + i, live & active[None, :, i]), (glob, live)])
            self.local.append(plan(parts, KL))
        parts = [(P + i, mask & active[None, :, i]) for i in range(N)]
        parts.append((glob, mask))
        parts.extend((j, mask & go[None, :, j]) for j in range(P))
        self.global_plan = plan(parts, KG)

    def attend(self, query, layer, direct):
        from ..models.attention import flash_attention

        b, _, heads, d = query.shape
        sources = [*layer["agent_caches"], *layer["local_hubs"], layer["global_hub"]]
        packed = getattr(self, "gathers", None)
        if packed is not None:
            lookup, indices, scratch, kernel = packed[bool(direct)]
            kernel(layer["gather_table"], indices, scratch)
        # The last F entries of each history are the just-refreshed current block.
        current = (self.hist - self.F) * self.L
        sources.extend(
            {k: cache[k][:, current : current + self.F * self.L] for k in ("k", "v")}
            for cache in layer["agent_caches"]
        )

        def apply(q, layout):
            if layout is None:
                return torch.zeros_like(q)
            result = []
            offset = 0
            for entry in layout:
                qi = q[:, offset : offset + entry.size]
                offset += entry.size
                if not entry.spans:
                    result.append(torch.zeros_like(qi))
                    continue

                if packed is not None:
                    src, lo, hi = lookup[id(entry)]
                    if src is None:
                        k = scratch[0:1, lo:hi]
                        v = scratch[1:2, lo:hi]
                    else:
                        k = sources[src]["k"][:, lo:hi].flatten(2)
                        v = sources[src]["v"][:, lo:hi].flatten(2)
                    result.append(
                        flash_attention(qi, k, v, heads, compatibility_mode=True)
                    )
                    continue

                def gather(field, spans=entry.spans):
                    items = [sources[idx][field][:, lo:hi] for idx, lo, hi in spans]
                    values = items[0] if len(items) == 1 else torch.cat(items, 1)
                    return values.reshape(b, -1, heads * d)

                result.append(
                    flash_attention(
                        qi,
                        gather("k"),
                        gather("v"),
                        heads,
                        compatibility_mode=True,
                        mask=entry.mask,
                    )
                )
            return result[0] if len(result) == 1 else torch.cat(result, 1)

        q = query.flatten(2)
        agent, local, glob = q.split(
            [self.F * self.local_L, self.F * self.N * self.KL, self.F * self.KG], 1
        )
        agent_out = apply(agent, self.agent[bool(direct)])
        local = local.reshape(b, self.F, self.N, self.KL, heads * d)
        out = [
            apply(local[:, :, i].reshape(b, -1, heads * d), layout).reshape(
                b, self.F, self.KL, heads * d
            )
            for i, layout in enumerate(self.local)
        ]
        local_out = torch.stack(out, dim=2).flatten(1, 3)
        return torch.cat((agent_out, local_out, apply(glob, self.global_plan)), dim=1)
