"""Persistent CUDA graphs and per-scene KV state for one DiT rank."""

import torch

from .attention_plan import BlockPlan, prepare_cursors
from .packed_gather import prepare_gather, prepare_tables

ACTION = ("action_temporal", "action_keyboard")


class TailGraph:
    """Capture refreshes only. First call per chunk always rolls KV eagerly.

    At saturation W+F, the relative mask and refresh offsets remain invariant
    under translations by F. RoPE is an input. One graph per layer and mode,
    reused serially across scenes after rebinding all history and text buffers.
    """

    def __init__(self, window):
        self.window = window
        self.graph = None
        self.calls = 0

    def eligible(self, start, cache):
        if start < self.window:
            return False
        if cache.get("last_graph_block") != start:
            cache["last_graph_block"] = start
            return False
        return True

    def replay(self, block, values, cache, text, start):
        if self.graph is None:
            if start != self.window or block.num_frame_per_block != 3:
                raise ValueError("Capture must begin at the first full window")
            self.buffers = [v.contiguous().clone() for v in values]
            self.snapshot = {}
            for name in ACTION:
                kv = cache[name]
                self.snapshot[name] = {
                    "k": kv["k"],
                    "v": kv["v"],
                    "global_end_index": kv["global_end_index"].cpu().clone(),
                    "local_end_index": kv["local_end_index"].cpu().clone(),
                }
                if int(self.snapshot[name]["local_end_index"]) != kv["k"].size(1):
                    raise ValueError("Cannot capture a partially filled action cache")
            self.text = None if text is None else {"kv": text["kv"]}
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = block._causal_tail(
                    *self.buffers, self.snapshot, self.text, start, True
                )
            cache["graph_bound"] = True
        else:
            if not cache.get("graph_bound"):
                for name in ACTION:
                    for field in ("k", "v"):
                        dest = self.snapshot[name][field]
                        dest.copy_(cache[name][field])
                        cache[name][field] = dest
                if text is not None:
                    for dst, src in zip(self.text["kv"], text["kv"], strict=True):
                        dst.copy_(src)
                cache["graph_bound"] = True
            for dst, src in zip(self.buffers, values, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise ValueError("CUDA graph inputs changed shape or dtype")
                dst.copy_(src)
        self.graph.replay()
        self.calls += 1
        return self.output


class RealtimeCache:
    """One instance per model and rank. Scenes run sequentially."""

    def __init__(self):
        self.graphs = []

    @property
    def replays(self):
        return sum(graph.calls for graph in self.graphs)

    def setup(self, stream):
        if stream.pipe.local_attn_size != 21:
            raise ValueError("Expected a 21-frame window")
        prepare_cursors(stream)
        prepare_tables(stream)
        if not self.graphs:
            self.graphs = [TailGraph(stream.pipe.local_attn_size) for _ in stream.kv]
        for layer, graph in zip(stream.kv, self.graphs, strict=True):
            layer["text_kv"] = {}
            layer["tail_graph"] = graph

    def prepare(self, stream, cond, parallel):
        plan = BlockPlan(stream, cond, parallel, compact=True)
        prepare_gather(stream, plan)
        constants = {}
        for layer in stream.kv:
            layer["action_constants"] = constants
            layer["inference_plan"] = plan
