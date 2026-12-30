"""CPU validation of compact gather addresses and steady refresh graph state."""

import pytest
from types import SimpleNamespace as NS

import torch
from multics.distill.attention_plan import BlockPlan
from multics.distill.packed_gather import pack_layout


@torch.no_grad()
def test_gather_index_mapping():
    rand = torch.Generator().manual_seed(10)
    mem = (torch.rand(14, 2, 4, generator=rand) > 0.43).repeat_interleave(3, 0)
    mem[6:9] = False
    mem[-3:] = True
    layer = dict(
        num_groups=2,
        num_local_hub_tokens=5,
        num_global_hub_tokens=6,
        hier_no_local_hub=False,
    )
    dit = NS(training=False, blocks=[NS(hier_direct_enabled=x) for x in (True, False)])
    stream = NS(
        pipe=NS(dit=dit, local_attn_size=21),
        kv=[layer],
        tokens_per_frame=16,
        anchor=torch.zeros(1),
        block_size=3,
    )
    sizes = [96] * 4 + [120, 120, 144]
    for start in range(0, 42, 3):
        stream.start = start
        end = start + 3
        lo = max(0, end - 24)
        window = mem[lo:end]
        cond = NS(
            membership=window,
            active=window.any(-1),
            global_only=~window.any(1),
            group_start=lo,
        )
        for player in range(4):
            p = BlockPlan(stream, cond, NS(player=player, players=4, shards=1), True)
            for direct in (False, True):
                lookup, idx = pack_layout(p, direct, sizes)
                for layout in [p.agent[direct], *p.local, p.global_plan]:
                    for e in layout or []:
                        if not e.spans:
                            continue
                        expected = []
                        for src, a, b in e.spans:
                            if src >= 7:
                                src -= 7
                                a += (end - lo - 3) * 4
                                b += (end - lo - 3) * 4
                            expected.extend((src, i) for i in range(a, b))
                        src, a, b = lookup[id(e)]
                        got = (
                            [(int(i) >> 24, int(i) & 0xFFFFFF) for i in idx[a:b]]
                            if src is None
                            else [(src, i) for i in range(a, b)]
                        )
                        assert got == expected


@torch.no_grad()
def test_action_text_and_graph_state(monkeypatch):
    # Emulate captured body on CPU using frozen offsets and persistent buffers.
    from multics.distill.realtime_cache import TailGraph
    from distill_fixture import make_pipe
    from multics.models.rope import precompute_freqs_cis
    from contextlib import nullcontext

    pipe = make_pipe()
    pipe.dit.eval()
    block = pipe.dit.blocks[0]
    pipe.local_attn_size = block.local_attn_size = 21
    torch.manual_seed(17)
    graph_cache = TailGraph(21)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph: nullcontext())

    class Replay:
        def replay(self):
            graph = cache["tail_graph"]
            graph.output.copy_(
                block._causal_tail(*graph.buffers, graph.snapshot, graph.text, 21, True)
            )

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Replay)
    for _ in range(2):
        streams = []
        for accelerated in [False, True]:
            layer = {}
            for key, b, tokens in [
                ("action_keyboard", 1, 12),
                ("action_temporal", 4, 1),
            ]:
                block._ensure_action_cache(
                    layer, key, b, 1, 128, tokens, 24, "cpu", torch.float32
                )
            if accelerated:
                layer.update(tail_graph=graph_cache, text_kv={})
            streams.append(layer)
        txt = torch.randn(1, 8, 128)
        for start in range(0, 42, 3):
            streams[1]["action_constants"] = {}
            for _ in range(5):
                vals = (
                    torch.randn(1, 12, 128),
                    txt,
                    torch.randn(1, 12, 24),
                    torch.randn(1, 3, 12, 128),
                    *(torch.randn(1, 12, 128) for _ in range(3)),
                    precompute_freqs_cis(128, start=start, end=start + 3).unsqueeze(1),
                )
                outputs = []
                for cache in streams:
                    graph = cache.get("tail_graph")
                    text = cache.get("text_kv")
                    if graph and graph.eligible(start, cache):
                        y = graph.replay(block, vals, cache, text, start)
                    else:
                        y = block._causal_tail(*vals, cache, text, start, True)
                    outputs.append(y)
                assert all(torch.equal(outputs[0], value) for value in outputs[1:])

    assert graph_cache.calls == 2 * 7 * 4


def test_sync_timing():
    from multics.distill.realtime import scene_timing, summarize

    records = [
        dict(
            rank=i,
            graph_replays=840 if i < 4 else 0,
            peak_gib=10,
            done=[] if i < 4 else list(range(1, 15)),
        )
        for i in range(8)
    ]
    records[4]["done"][7] += 0.25
    records[5]["done"][13] += 0.5
    t = scene_timing(records)
    assert t["rollout_seconds"] == 14.5 and t["steady_seconds"] == 6.25
    assert t["steady_fps"] == 72 / 6.25
    other = dict(t, rollout_seconds=15.5, steady_seconds=7.75)
    combined = summarize([t, other])
    assert combined["synchronized_video_fps"] == 330 / 30
    assert combined["steady_fps"] == 144 / 14
    records[1]["graph_replays"] = 0
    with pytest.raises(ValueError, match="replay count"):
        scene_timing(records)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton kernel")
def test_bf16_fused_gather():
    from multics.distill.gather_kernel import gather_kv
    from multics.distill.packed_gather import prepare_tables

    group = [
        dict(
            k=torch.randn(1, 9, 12, 128, device="cuda", dtype=torch.bfloat16),
            v=torch.randn(1, 9, 12, 128, device="cuda", dtype=torch.bfloat16),
        )
        for _ in range(3)
    ]
    layer = dict(agent_caches=group[:1], local_hubs=group[1:2], global_hub=group[2])
    prepare_tables(NS(kv=[layer]))
    rows = [(0, 0), (2, 8), (1, 3), (0, 1), (1, 3)]
    idx = torch.tensor(
        [(i << 24) + j for i, j in rows], device="cuda", dtype=torch.int32
    )
    out = group[0]["k"].new_empty((2, len(rows), 1536))
    gather_kv(layer["gather_table"], idx, out)
    for a, key in enumerate(("k", "v")):
        expected = torch.stack([group[i][key][0, j].flatten() for i, j in rows])
        assert torch.equal(out[a], expected)
