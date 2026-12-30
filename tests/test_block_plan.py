"""Compare the compact key sequence with the reference mask on CPU."""

from types import SimpleNamespace as NS

import pytest
import torch

from multics.distill.attention_plan import BlockPlan


def unpack(layout):
    rows = []
    for entry in layout:
        keys = [(s, j) for s, lo, hi in entry.spans for j in range(lo, hi)]
        for t in range(entry.size):
            if entry.mask is None:
                rows.append(keys)
            else:
                rows.append(
                    [
                        k
                        for k, keep in zip(keys, entry.mask[t].tolist(), strict=True)
                        if keep
                    ]
                )
    return rows


@pytest.mark.parametrize("window", [3, 7, 21])
@torch.no_grad()
def test_compact_kv_order(window):
    rng = torch.Generator().manual_seed(window)
    frames = 42
    mem = (torch.rand(14, 2, 4, generator=rng) > 0.45).repeat_interleave(3, dim=0)
    mem[3:6] = False
    mem[6:9] = True
    active = mem.any(-1)
    global_only = ~mem.any(1)
    layer = dict(
        num_groups=2,
        num_local_hub_tokens=5,
        num_global_hub_tokens=6,
        hier_no_local_hub=False,
    )
    dit = NS(training=False, blocks=[NS(hier_direct_enabled=x) for x in [True, False]])
    stream = NS(
        pipe=NS(dit=dit, local_attn_size=window),
        kv=[layer],
        tokens_per_frame=16,
        anchor=torch.zeros(1),
        block_size=3,
    )
    for start in (0, 3, 6, 12, 21, 24, frames - 3):
        end = start + 3
        stream.start = start
        lo = max(0, (end - window - 3) // 3 * 3)
        cond = NS(
            membership=mem[lo:end],
            active=active[lo:end],
            global_only=global_only[lo:end],
            group_start=lo,
        )
        for player in range(4):
            cp = NS(players=4, player=player, shards=1)
            a, b = [BlockPlan(stream, cond, cp, compact=x) for x in (False, True)]
            for direct in (False, True):
                assert unpack(a.agent[direct]) == unpack(b.agent[direct])
            for x, y in zip(a.local, b.local, strict=True):
                assert unpack(x or []) == unpack(y or [])
            assert unpack(a.global_plan) == unpack(b.global_plan)
