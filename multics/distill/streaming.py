"""Bounded-context autoregression for the Multics hierarchical Wan model."""

from dataclasses import dataclass

import torch

from ..pipelines.wan_video_Nplayers import model_fn_wan_video_causal


@dataclass
class BlockConditions:
    """Inputs for one block, plus the retained action and membership history."""

    keyboard: torch.Tensor
    mouse: torch.Tensor
    camera: torch.Tensor | None
    labels: torch.Tensor
    active: torch.Tensor
    membership: torch.Tensor | None
    global_only: torch.Tensor | None
    action_start: int
    group_start: int


@dataclass
class LatentScene:
    """Adapter for precomputed, synchronized Multics dataset rows."""

    latents: torch.Tensor
    context: torch.Tensor
    keyboard: torch.Tensor
    mouse: torch.Tensor
    camera: torch.Tensor | None
    labels: torch.Tensor
    active: torch.Tensor
    membership: torch.Tensor | None
    global_only: torch.Tensor | None

    def __post_init__(self):
        frames, players = self.labels.shape
        if self.latents.ndim != 5 or self.latents.shape[0] != players:
            raise ValueError("Latents and group labels must describe the same players")
        if self.active.ndim != 2 or len(self.active) != frames:
            raise ValueError(
                "Active-group metadata must cover every conditioned latent"
            )
        if self.camera is not None and self.camera.shape[:2] != (players, frames):
            raise ValueError("Camera must be [players, latent frames, camera features]")
        for actions, width in ((self.keyboard, 23), (self.mouse, 2)):
            if (
                actions.ndim != 3
                or actions.shape[0] != players
                or actions.shape[2] != width
                or not 4 * (frames - 1) <= actions.shape[1] <= 4 * frames
            ):
                raise ValueError(
                    "Action timeline must match the players and 4× latent stride"
                )
        if self.membership is not None and (
            self.membership.shape != (frames, self.active.shape[1], players)
            or self.global_only is None
            or self.global_only.shape != (frames, players)
        ):
            raise ValueError(
                "Membership and global-only masks must cover every conditioned latent"
            )

    @classmethod
    def from_row(cls, row, pipe):
        def feature(name):
            value = row.get(name)
            return None if value is None else value.to(pipe.device)

        latents = feature("latents").to(pipe.torch_dtype)
        context = row.get("prompt_emb", {}).get("context")
        if context is None:
            raise ValueError(
                "The distillation dataset requires precomputed text context"
            )
        return cls(
            latents,
            context.to(pipe.device, pipe.torch_dtype),
            feature("keyboard")[:, :-1].to(pipe.torch_dtype),
            feature("mouse")[:, :-1].to(pipe.torch_dtype),
            feature("camera_pose"),
            feature("group_labels"),
            feature("active_group"),
            feature("membership"),
            feature("global_only"),
        )

    def conditions(self, start, frames, window, block_size):
        end = start + frames
        if end > len(self.labels):
            raise ValueError(
                f"Conditions end at frame {len(self.labels)}, requested {end}"
            )
        # Retain enough metadata for every key still resident, including masked keys.
        group_start = max(0, (end - window - block_size) // block_size * block_size)
        action_start = 4 * max(0, start - 2)
        action_end = 4 * end
        return BlockConditions(
            self.keyboard[:, action_start:action_end],
            self.mouse[:, action_start:action_end],
            self.camera[:, start:end] if self.camera is not None else None,
            self.labels[start:end],
            self.active[group_start:end]
            if self.membership is not None
            else self.active[start:end],
            self.membership[group_start:end] if self.membership is not None else None,
            self.global_only[group_start:end] if self.global_only is not None else None,
            action_start,
            group_start,
        )


class CausalStream:
    """Session-local KV. The caller supplies conditions without a future GT video."""

    def __init__(self, pipe, anchor, context):
        if pipe.local_attn_size < pipe.num_frame_per_block:
            raise ValueError(
                "Streaming requires a finite window at least one block wide"
            )
        if anchor.ndim != 5 or anchor.shape[2] != 1 or len(anchor) != pipe.num_players:
            raise ValueError("Anchor must be [players, channels, 1, height, width]")
        self.pipe, self.anchor, self.context = pipe, anchor, context
        self.start = 0
        self.block_size = pipe.num_frame_per_block
        _, ph, pw = pipe.dit.patch_size
        height, width = anchor.shape[-2:]
        if height % ph or width % pw:
            raise ValueError("Anchor resolution must divide evenly into DiT patches")
        self.tokens_per_frame = height // ph * (width // pw) * len(anchor)
        previous = pipe.kv_cache1, pipe.crossattn_cache, pipe.frame_seq_length
        try:
            pipe.frame_seq_length = self.tokens_per_frame // len(anchor)
            pipe._initialize_kv_cache(1, anchor.dtype, anchor.device)
            self.kv = pipe.kv_cache1
        finally:
            pipe.kv_cache1, pipe.crossattn_cache, pipe.frame_seq_length = previous

    def anchored(self, video):
        if self.start == 0:
            return torch.cat((self.anchor, video[:, :, 1:]), dim=2)
        return video

    def flow(self, noisy, sigma, cond):
        if len(cond.labels) != noisy.shape[2]:
            raise ValueError("Each block needs one grouping label per latent frame")
        timestep = torch.full(
            (len(noisy), noisy.shape[2]),
            float(sigma) * self.pipe.scheduler.num_train_timesteps,
            device=noisy.device,
            dtype=torch.float32,
        )
        if not self.start:
            timestep[:, 0] = 0
        return model_fn_wan_video_causal(
            self.pipe.dit,
            self.anchored(noisy),
            timestep,
            self.context,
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
            camera_pose_full=cond.camera,
            camera_start=self.start,
            action_start=cond.action_start,
            group_start=cond.group_start,
            loss_type="diffusion_forcing",
        )

    @torch.no_grad()
    def warm_anchor(self, cond):
        if self.start != 0:
            raise ValueError("Anchor warmup must precede the first block")
        self.flow(self.anchor, 0, cond)

    @torch.no_grad()
    def commit(self, clean, cond):
        self.flow(clean, 0, cond)
        self.start += clean.shape[2]


def denoise_step(stream, current, flow, sigma, next_sigma, noise, *, renoise):
    if renoise:
        clean = current.float() - sigma * flow.float()
        if next_sigma:
            clean = (1 - next_sigma) * clean + next_sigma * noise(current.shape[2])
        return stream.anchored(clean.to(current.dtype))
    return stream.anchored(current + (next_sigma - sigma) * flow)


def rollout_blocks(pipe, scene, sigmas, noise, stop, *, renoise=True):
    """Yield committed latent blocks; callers can decode and release them immediately."""
    stream = CausalStream(pipe, scene.latents[:, :, :1], scene.context)
    window = pipe.local_attn_size
    block = stream.block_size
    if stop < 1 or stop % block or stop > len(scene.labels):
        raise ValueError(
            "Rollout length must be a positive whole number of conditioned blocks"
        )
    with torch.no_grad():
        stream.warm_anchor(scene.conditions(0, 1, window, block))
    for start in range(0, stop, block):
        with torch.no_grad():
            cond = scene.conditions(start, block, window, block)
            current = stream.anchored(noise(block))
            for sigma, next_sigma in zip(sigmas, sigmas[1:]):
                current = denoise_step(
                    stream,
                    current,
                    stream.flow(current, sigma, cond),
                    sigma,
                    next_sigma,
                    noise,
                    renoise=renoise,
                )
            stream.commit(current, cond)
        yield current


def decode_video_blocks(vae, latent_blocks):
    """Decode the Wan2.2 VAE stream with a private causal-convolution state."""
    from ..models.wan_video_vae import count_conv3d, unpatchify

    model = vae.model
    cache = [None] * count_conv3d(model.decoder)
    first = True
    for latents in latent_blocks:
        with torch.no_grad():
            mean, inv_std = [
                value.to(device=latents.device, dtype=latents.dtype).view(
                    1, -1, 1, 1, 1
                )
                for value in vae.scale
            ]
            decoded = []
            chunks = model.conv2(latents / inv_std + mean).split(1, dim=2)
            for chunk in chunks:
                pixels = model.decoder(
                    chunk, feat_cache=cache, feat_idx=[0], first_chunk=first
                )
                decoded.append(unpatchify(pixels, patch_size=2).clamp_(-1, 1))
                first = False
        yield latents, torch.cat(decoded, dim=2)
