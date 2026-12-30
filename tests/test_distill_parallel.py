"""Test the real streaming blocks with four to sixteen CPU ranks, including cache eviction."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from distill_fixture import make_pipe, make_scene, render_blocks

from multics.distill.adapters import DistillationRoles
from multics.distill.player_parallel import PlayerParallel
from multics.distill.streaming import decode_video_blocks
from multics.models.wan_video_vae import VideoVAE38_


@torch.no_grad()
def check_world(rank, init, dtype, world):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    dist.init_process_group(
        "gloo",
        init_method=init,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=60),
    )
    try:
        cp = PlayerParallel(dist.group.WORLD, 4)
        long_clip = dtype == torch.bfloat16
        pipe = make_pipe(window=21 if long_clip else 7)
        pipe.torch_dtype = dtype
        pipe.dit.to(dtype=dtype)
        roles = DistillationRoles(pipe.dit, 16, 2)
        roles.select("student")
        for layer in roles.layers.values():
            layer.up["student"].normal_(std=0.01)
        scene = make_scene(42 if long_clip else 12, dtype, per_player=True)
        expected = render_blocks(pipe, scene)
        actual = render_blocks(pipe, scene, cp)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

        vae = SimpleNamespace(
            model=VideoVAE38_(dim=8, dec_dim=8, z_dim=4, num_res_blocks=1).eval(),
            scale=[torch.randn(4), torch.rand(4) + 0.5],
        )

        def vae_inputs(blocks):
            return (x[:, :4, :, :2, :2].float() for x in blocks)

        original = decode_video_blocks(vae, vae_inputs(expected))
        split = cp.decode(vae, vae_inputs(actual))
        assert len(expected) == len(scene.labels) // 3
        for _, (_, ref), (_, rgb) in zip(expected, original, split, strict=True):
            torch.testing.assert_close(rgb, ref[cp.local], atol=1e-5, rtol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world,dtype",
    [(4, torch.float32), (4, torch.bfloat16), (8, torch.float32), (16, torch.float32)],
)
def test_player_parallel(tmp_path, monkeypatch, dtype, world):
    monkeypatch.setenv("WAN_HIER_INFER_KERNEL", "sdpa")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch.multiprocessing.start_processes(
        check_world,
        args=((tmp_path / "init").as_uri(), dtype, world),
        nprocs=world,
        start_method="fork",
    )


@torch.no_grad()
def check_async_routing(rank, init):
    """Use real Gloo subgroups to test the four independent handoffs."""
    from unittest.mock import patch
    from multics.distill import realtime

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init, rank=rank, world_size=8, timeout=timedelta(seconds=60)
    )
    try:
        pipe = SimpleNamespace(
            dit=SimpleNamespace(blocks=range(30)),
            vae=None,
            device="cpu",
            torch_dtype=torch.bfloat16,
        )
        pipeline = realtime.FourPlayerPipeline(pipe, (), 0)

        def blocks(pipe, scene, sigmas, noise, stop, *, parallel, realtime):
            assert stop == 6 and parallel.player == rank and parallel.shards == 1
            for i in range(2):
                yield (
                    (torch.arange(4, dtype=pipe.torch_dtype) + i * 4)
                    .view(4, 1, 1, 1, 1)
                    .expand(4, 48, 3, 22, 40)
                )

        def decode(vae, latents):
            for i, z in enumerate(latents):
                assert torch.all(z == rank - 4 + 4 * i)
                yield z, z.flatten()[0].expand(1, 3, 9 if i == 0 else 12, 352, 640)

        with (
            patch.object(realtime, "inference_blocks", blocks),
            patch.object(realtime, "decode_video_blocks", decode),
            patch.object(torch.cuda, "synchronize", lambda: None),
        ):
            outputs = list(pipeline.stream(None, 2))
        assert len(outputs) == (0 if rank < 4 else 2)
    finally:
        dist.destroy_process_group()


def test_async_decoder_routing(monkeypatch, tmp_path):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("WAN_HIER_INFER_KERNEL", "sdpa")
    torch.multiprocessing.start_processes(
        check_async_routing,
        args=((tmp_path / "async").as_uri(),),
        nprocs=8,
        start_method="fork",
    )
