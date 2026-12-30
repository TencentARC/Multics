"""One synchronized world per process group, one or more spatial shards per player (inference only)."""

import os

import torch
import torch.distributed as dist


class PlayerParallel:
    def __init__(self, group, players):
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        if players < 1 or self.size % players or not 0 <= self.rank < self.size:
            raise ValueError("Expected an equal number of ranks per player")
        self.players = players
        self.shards = self.size // players
        self.player, self.shard = divmod(self.rank, self.shards)
        self.decode_owner = self.shard == 0
        if os.environ.get("WAN_HIER_INFER_KERNEL", "sdpa").strip().lower() != "sdpa":
            raise ValueError("Player-parallel inference requires SDPA")
        self.local = slice(self.player, self.player + 1)

    def split_tokens(self, value, frames):
        """Slice patches inside every frame, preserving ordered temporal histories."""
        if self.shards == 1:
            return value
        if value.shape[1] % (frames * self.shards):
            raise ValueError("Patches per frame must divide evenly over spatial shards")
        parts = value.unflatten(1, (frames, self.shards, -1))
        return parts[:, :, self.shard].flatten(1, 2).contiguous()

    def gather_tokens(self, value, frames):
        # [rank,F*Llocal,D] -> [player,F*L,D] for unpatchify.
        full = self.gather(value)
        full = full.unflatten(0, (self.players, self.shards)).unflatten(2, (frames, -1))
        return full.transpose(1, 2).flatten(1, 3)

    def gather(self, value):
        """Concatenate rank-local tensors in original player order."""
        value = value.contiguous()
        out = value.new_empty((self.size * value.size(0), *value.shape[1:]))
        dist.all_gather_into_tensor(out, value, group=self.group)
        return out

    def gather_kv(self, k, v):
        # Combine the two collectives. Never send history or hub projections.
        if k.size(0) != 1 or k.dtype != v.dtype:
            raise ValueError("Expected one scene with matching K/V dtype")
        kv = self.gather(torch.cat((k[0], v[0]), dim=0))
        if self.shards == 1:
            return kv[0::2].unsqueeze(0), kv[1::2].unsqueeze(0)
        # Rank order is [player, spatial shard]. Rebuild complete keys per frame.
        kv = kv.unflatten(0, (self.players, self.shards, 2))
        kv = kv.permute(2, 0, 3, 1, 4, 5, 6).flatten(3, 4)
        return kv[0].unsqueeze(0), kv[1].unsqueeze(0)

    def decode(self, vae, blocks):
        """Keep the causal decoder cache local and continuous across all chunks."""
        from .streaming import decode_video_blocks

        return decode_video_blocks(vae, (x[self.local] for x in blocks))
