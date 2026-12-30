"""Cold-start four-step sampling and full-window score evaluation."""

import torch

from . import losses
from .adapters import flow_to_clean
from .streaming import CausalStream, denoise_step

SIGMAS = (1.0, 0.9375, 5 / 6, 0.625)


class PublicStream(CausalStream):
    def __init__(self, pipe, anchor, context, *, parallel=None):
        super().__init__(pipe, anchor, context)
        # FSDP reconstructs input dicts while moving arguments. Lazily inserting
        # action caches inside forward would not update the caller's dict; past
        # action KV then disappears between chunks. Preallocate all mutable state.
        from ..models.blocks import DiTBlock

        heads = pipe.dit.blocks[0].self_attn.num_heads
        dim = pipe.dit.blocks[0].self_attn.head_dim
        patches = self.tokens_per_frame // len(anchor)
        frames = pipe.local_attn_size + self.block_size
        local_players = len(anchor) if parallel is None else 1
        if parallel is not None:
            if patches % parallel.shards:
                raise ValueError("Unequal spatial shards")
            patches //= parallel.shards
        for cache in self.kv:
            if parallel is not None:
                cache["player_parallel"] = parallel
            DiTBlock._ensure_action_cache(
                cache,
                "action_temporal",
                local_players * patches,
                heads,
                dim,
                1,
                frames,
                anchor.device,
                anchor.dtype,
            )
            DiTBlock._ensure_action_cache(
                cache,
                "action_keyboard",
                local_players,
                heads,
                dim,
                12,
                frames,
                anchor.device,
                anchor.dtype,
            )

    def flow(self, noisy, sigma, cond):
        timestep = torch.full(
            (len(noisy), noisy.shape[2]),
            float(sigma) * 1000,
            device=noisy.device,
            dtype=torch.float32,
        )
        if self.start == 0:
            timestep[:, 0] = 0
        return self.pipe.dit(
            self.anchored(noisy).to(self.pipe.torch_dtype),
            timestep,
            self.context,
            training_mode="stream",
            keyboard=cond.keyboard,
            mouse=cond.mouse,
            kv_cache=self.kv,
            crossattn_cache=[None] * len(self.kv),
            current_start=self.start * self.tokens_per_frame,
            cache_start=self.start * self.tokens_per_frame,
            group_labels=cond.labels,
            active_group=cond.active,
            membership=cond.membership,
            global_only=cond.global_only,
            camera_pose=cond.camera,
            camera_start=self.start,
            action_start=cond.action_start,
            group_start=cond.group_start,
        )


def conditions(scene):
    return dict(
        mouse=scene.mouse,
        keyboard=scene.keyboard,
        camera_pose=scene.camera,
        group_labels=scene.labels,
        active_group=scene.active,
        membership=scene.membership,
        global_only=scene.global_only,
    )


def timestep_for(scene, sigma):
    t = torch.full(
        (scene.latents.shape[0], scene.latents.shape[2]),
        float(sigma) * 1000,
        device=scene.latents.device,
        dtype=torch.float32,
    )
    t[:, 0] = 0
    return t


def anchor(output, scene):
    return torch.cat((scene.latents[:, :, :1].to(output.dtype), output[:, :, 1:]), 2)


@torch.no_grad()
def inference_blocks(
    pipe, scene, sigmas, noise, stop, *, renoise=True, parallel=None, realtime=None
):
    """Use the same cold first block as the training rollout."""
    if tuple(sigmas) != (*SIGMAS, 0.0) or not renoise:
        raise ValueError("Distilled student expects the four-step renoising sampler")
    if parallel is not None and (
        parallel.players != len(scene.latents) or pipe.dit.training
    ):
        raise ValueError("Player sharding requires eval mode and matching player count")
    stream = PublicStream(
        pipe, scene.latents[:, :, :1], scene.context, parallel=parallel
    )
    if realtime is not None:
        if parallel is None or parallel.shards != 1 or stream.block_size != 3:
            raise ValueError(
                "Real-time generation requires one DiT rank per player and three-frame blocks"
            )
        realtime.setup(stream)
    for start in range(0, stop, 3):
        cond = scene.conditions(start, 3, pipe.local_attn_size, 3)
        if realtime is not None:
            realtime.prepare(stream, cond, parallel)
        x = stream.anchored(noise(3))
        for sigma, nxt in zip(sigmas, sigmas[1:]):
            x = denoise_step(
                stream, x, stream.flow(x, sigma, cond), sigma, nxt, noise, renoise=True
            )
        stream.commit(x, cond)
        yield x


class WindowTrainer:
    def __init__(self, student, teacher, critic, blank_context, rng):
        self.student, self.teacher, self.critic = student, teacher, critic
        self.blank_context, self.rng = blank_context, rng

    def noised(self, scene, output):
        sigma = losses.score_sigma(self.rng, output.device)
        noise = torch.randn(
            output.shape, generator=self.rng, device=output.device, dtype=torch.float32
        )
        noisy = anchor((1 - sigma) * output.detach().float() + sigma * noise, scene)
        return sigma, noise, noisy

    def score(self, pipe, scene, noisy, sigma, unconditional=False):
        context = self.blank_context if unconditional else scene.context
        flow = pipe.dit(
            noisy.to(pipe.torch_dtype),
            timestep_for(scene, sigma),
            context,
            training_mode="sgf_score",
            **conditions(scene),
        )
        return flow, anchor(flow_to_clean(noisy, flow, sigma), scene)

    def critic_loss(self, scene):
        with torch.no_grad():
            output = self.sample(scene, grad=False)
            sigma, noise, noisy = self.noised(scene, output)
        flow, _ = self.score(self.critic, scene, noisy, sigma)
        return losses.critic_loss(
            flow.unsqueeze(0), output.unsqueeze(0), noise.unsqueeze(0)
        ), {}
