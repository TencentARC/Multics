"""Window-wide Self Forcing with detached streaming history.

Reference: Causal-Forcing/pipeline/self_forcing_training.py, spatial denoising
loop and no-grad context refresh. Unlike its optional last-21-frame truncation,
every generated position in this training window carries a gradient.
"""

import copy

import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointWrapper,
)
from torch.utils._pytree import tree_flatten, tree_map

from . import losses
from .adapters import RoleLinear, flow_to_clean
from .rollout import SIGMAS, PublicStream, WindowTrainer


def detached_copy(tree):
    return tree_map(
        lambda x: x.detach().clone() if isinstance(x, torch.Tensor) else x, tree
    )


class SelfForcingBlock(CheckpointWrapper):
    """Checkpoint only active graphs; isolate mutable KV from later chunks.

    Saving a reference to the live rolling cache is incorrect: the next chunk
    overwrites it before backward. Each gradient-bearing block snapshots its
    detached input cache, and each checkpoint invocation gets a private copy.
    """

    def forward(self, *args, **kwargs):
        block = self._checkpoint_wrapped_module
        leaves, _ = tree_flatten((args, kwargs))
        active = any(
            isinstance(m, RoleLinear) and m.role in m.down for m in block.modules()
        )
        needs_grad = torch.is_grad_enabled() and (
            active
            or any(isinstance(x, torch.Tensor) and x.requires_grad for x in leaves)
        )
        if not needs_grad:
            return block(*args, **kwargs)
        stream = kwargs.get("stream_kwargs")
        if stream is None:
            return super().forward(*args, **kwargs)
        snapshot = detached_copy(stream)

        # Bind all arguments per call; never capture a mutable loop variable.
        def invoke(*inputs, **options):
            options["stream_kwargs"] = detached_copy(snapshot)
            return block(*inputs, **options)

        return self.checkpoint_fn(invoke, *args, **kwargs)


def install_checkpoints(model):
    for i, block in enumerate(model.blocks):
        model.blocks[i] = SelfForcingBlock(block)


def rollout(pipe, scene, rng, *, grad, exit_index=None):
    if scene.latents.shape[2] % 3:
        raise ValueError("Expected complete three-latent chunks")
    if exit_index is None:
        sampled = torch.randint(len(SIGMAS), (), generator=rng, device=pipe.device)
        # Match Self Forcing's generate_and_sync_list: equal denoising work on
        # all ranks avoids waiting for the slowest randomly selected exit.
        if dist.is_initialized():
            dist.broadcast(sampled, src=0)
        exit_index = int(sampled)
    if exit_index not in range(len(SIGMAS)):
        raise ValueError("Invalid denoising exit")
    stream = PublicStream(pipe, scene.latents[:, :, :1], scene.context)
    outputs = []
    for start in range(0, scene.latents.shape[2], 3):
        cond = scene.conditions(start, 3, pipe.local_attn_size, 3)
        current = torch.randn(
            scene.latents[:, :, :3].shape,
            generator=rng,
            device=pipe.device,
            dtype=pipe.torch_dtype,
        )
        current = stream.anchored(current)
        for index, sigma in enumerate(SIGMAS):
            with torch.set_grad_enabled(grad and index == exit_index):
                clean = stream.anchored(
                    flow_to_clean(current, stream.flow(current, sigma, cond), sigma)
                )
            if index == exit_index:
                break
            with torch.no_grad():
                noise = torch.randn(
                    clean.shape,
                    generator=rng,
                    device=pipe.device,
                    dtype=pipe.torch_dtype,
                )
                nxt = SIGMAS[index + 1]
                current = stream.anchored(
                    ((1 - nxt) * clean + nxt * noise).to(pipe.torch_dtype)
                )
        outputs.append(clean)
        stream.commit(clean.detach().to(pipe.torch_dtype), cond)
    return torch.cat(outputs, dim=2)


class SelfForcingTrainer(WindowTrainer):
    """Same window DMD/flow-matching objectives; no SGF history-gradient replay."""

    def __init__(self, pipe, adapters, blank, rng):
        self.adapters = adapters
        pipes = {name: copy.copy(pipe) for name in ("student", "teacher", "critic")}
        self.names = {id(p): name for name, p in pipes.items()}
        super().__init__(
            pipes["student"], pipes["teacher"], pipes["critic"], blank, rng
        )
        self.sigmas = (*SIGMAS, 0.0)

    def sample(self, scene, grad):
        self.adapters.select("student")
        return rollout(self.student, scene, self.rng, grad=grad)

    def score(self, pipe, scene, noisy, sigma, unconditional=False):
        self.adapters.select(self.names[id(pipe)])
        return super().score(pipe, scene, noisy, sigma, unconditional)

    def student_loss(self, scene):
        output = self.sample(scene, grad=True)
        sigma, _, noisy = self.noised(scene, output)
        with torch.no_grad():
            _, fake = self.score(self.critic, scene, noisy, sigma)
            # Use only the conditional teacher prediction, without CFG.
            _, real = self.score(self.teacher, scene, noisy, sigma)
        return losses.student_loss(
            output.unsqueeze(0), real.unsqueeze(0), fake.unsqueeze(0)
        )
