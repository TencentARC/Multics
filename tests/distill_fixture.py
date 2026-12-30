"""A two-block CPU model with action, pose, grouping and camera control."""

import copy

import pytest
import torch
from torch import nn

from multics.distill.rollout import SIGMAS, inference_blocks
from multics.distill.streaming import LatentScene
from multics.models.wan_video_dit import WanModel
from multics.pipelines.wan_video_Nplayers import WanVideoNPlayersPipeline


def make_pipe(window=7, *, depth=2):
    pipe = WanVideoNPlayersPipeline(device="cpu", torch_dtype=torch.float32)
    dim = 128
    pipe.dit = WanModel(
        dim=dim,
        in_dim=48,
        out_dim=48,
        ffn_dim=192,
        text_dim=4096,
        freq_dim=32,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=1,
        num_layers=depth,
        has_image_input=False,
    )
    pipe.num_players, pipe.num_transformer_blocks = 4, depth
    pipe.dit.keyboard_embedding = nn.Linear(23, dim)
    for block in pipe.dit.blocks:
        block.action_mlp = nn.Sequential(
            nn.LayerNorm(dim + 24),
            nn.Linear(dim + 24, dim + 24),
            nn.GELU(),
            nn.Linear(dim + 24, dim),
            nn.LayerNorm(dim),
        )
        block.action_temporal_attn = copy.deepcopy(block.self_attn)
        block.action_cross_attn = copy.deepcopy(block.cross_attn)
    pipe.dit.enable_simplex_rope(pool_size=10)
    pipe.dit.enable_camera_pose_alignment()
    pipe.enable_stage2(
        num_hub_tokens=16,
        local_attn_size=window,
        num_frame_per_block=3,
        num_groups=2,
        num_local_hub_tokens=5,
        num_global_hub_tokens=6,
        hier_direct_schedule="uniform",
        hier_direct_frac=1.0,
    )
    pipe.dit.eval()
    return pipe


def make_scene(frames=12, dtype=torch.float32, *, per_player=False):
    labels = torch.tensor([[0, 0, 1, 1]] * 6 + [[0, 1, 1, 0]] * 6)
    labels = labels.repeat((frames + 11) // 12, 1)[:frames]
    membership = torch.nn.functional.one_hot(labels, 2).permute(0, 2, 1).bool()
    if per_player:
        # Exercise overlapping membership and a player with only global access.
        membership[3:6, :, 0] = True
        membership[6:9, :, 2] = False
    return LatentScene(
        torch.randn(4, 48, frames, 4, 4, dtype=dtype),
        torch.randn(4 if per_player else 1, 8, 4096, dtype=dtype),
        torch.randn(4, 4 * frames, 23, dtype=dtype),
        torch.randn(4, 4 * frames, 2, dtype=dtype),
        torch.randn(4, frames, 12),
        labels,
        membership.any(-1),
        membership,
        ~membership.any(1),
    )


def render_blocks(pipe, scene, parallel=None):
    rng = torch.Generator().manual_seed(0)
    players, channels, frames, height, width = scene.latents.shape

    def noise(n):
        shape = (players, channels, n, height, width)
        return torch.randn(shape, generator=rng, dtype=scene.latents.dtype)

    return list(
        inference_blocks(pipe, scene, (*SIGMAS, 0.0), noise, frames, parallel=parallel)
    )


@pytest.fixture
def example(monkeypatch):
    monkeypatch.setenv("WAN_HIER_INFER_KERNEL", "sdpa")
    torch.set_num_threads(2)
    torch.manual_seed(13)
    return make_pipe(), make_scene()
