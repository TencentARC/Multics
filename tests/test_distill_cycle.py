"""Exercise a complete update cycle and reload only the student for inference."""

import copy
import math
from types import SimpleNamespace

import torch

from multics.distill.adapters import DistillationRoles
from multics.distill.runtime import adapter_step
from multics.distill.self_forcing import SelfForcingTrainer, install_checkpoints

pytest_plugins = ["distill_fixture"]


def test_checkpoint_round_trip(example, tmp_path):
    from distill_fixture import render_blocks

    pipe, scene = example
    base = copy.deepcopy(pipe)
    roles = DistillationRoles(pipe.dit, 16, 1, critic_blocks=2)
    install_checkpoints(pipe.dit)
    groups = {key: roles.parameters(key) for key in ("student", "critic")}
    optimizers = {
        key: torch.optim.AdamW(
            params, lr=1e-4 if key == "student" else 2e-4, betas=(0.0, 0.999)
        )
        for key, params in groups.items()
    }
    trainer = SelfForcingTrainer(
        pipe, roles, torch.zeros_like(scene.context), torch.Generator().manual_seed(19)
    )
    replica = SimpleNamespace(world=1, checked=lambda name, fn: fn())
    for role in ("critic", "critic", "critic", "student"):

        def objective():
            loss, _ = getattr(trainer, role + "_loss")(scene)
            roles.select(role)
            return loss

        loss, norm = adapter_step(replica, optimizers[role], groups[role], objective)
        assert math.isfinite(loss) and math.isfinite(norm) and norm > 0
        # adapter_step checks the active gradients before clearing them.
        other = "critic" if role == "student" else "student"
        assert all(p.grad is None for p in groups[other])
        assert all(p.grad is None for p in pipe.dit.parameters() if not p.requires_grad)

    path = tmp_path / "student.pt"
    torch.save(roles.state("student"), path)
    fresh = DistillationRoles(base.dit, 16, 1)
    fresh.restore("student", torch.load(path, weights_only=True))
    fresh.select("student")
    roles.select("student")

    torch.testing.assert_close(
        render_blocks(pipe, scene), render_blocks(base, scene), atol=0, rtol=0
    )


def test_base_inference_with_inactive_adapters(example):
    """Check the original cached inference path, including CFG and cache rollover."""
    pipe, scene = example
    pipe.frame_seq_length = 4
    pipe.load_models_to_device = lambda *args: None
    pipe.encode_prompt = lambda prompt, positive: {
        "context": scene.context if positive else torch.zeros_like(scene.context)
    }
    # Compare every latent before video decoding and quantization.
    pipe.decode_video = lambda z, **kwargs: z
    pipe.tensor2video = lambda z: z
    teacher = copy.deepcopy(pipe)
    roles = DistillationRoles(teacher.dit, 16, 1, critic_blocks=2)
    with torch.no_grad():
        for layer in roles.layers.values():
            for up in layer.up.values():
                up.normal_(std=0.01)
    roles.select("teacher")

    def render(model, scale):
        return torch.stack(
            model.causal_inference(
                prompt="",
                video_latents=scene.latents,
                keyboard=scene.keyboard,
                mouse=scene.mouse,
                height=64,
                width=64,
                num_frames=45,
                seed=123,
                num_inference_steps=4,
                cfg_scale=scale,
                camera_pose=scene.camera,
                group_labels=scene.labels,
                active_group=scene.active,
                membership=scene.membership,
                global_only=scene.global_only,
                return_both_players=True,
            )
        )

    for scale in (1.0, 5.0):
        expected = render(pipe, scale)
        assert expected.shape == scene.latents.shape and expected.isfinite().all()
        torch.testing.assert_close(render(teacher, scale), expected, atol=0, rtol=0)
