"""Causal few-step initialization and conditional DMD on student-generated history."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class RoleLinear(nn.Module):
    """Frozen Wan projection with independent FP32 student and critic adapters."""

    def __init__(self, base, rank, roles):
        super().__init__()
        self.base = base
        self.role = "teacher"
        self.down = nn.ParameterDict()
        self.up = nn.ParameterDict()
        for name in roles:
            self.down[name] = nn.Parameter(
                torch.empty(rank, base.in_features, device=base.weight.device)
            )
            self.up[name] = nn.Parameter(
                torch.zeros(base.out_features, rank, device=base.weight.device)
            )
            nn.init.kaiming_uniform_(self.down[name], a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, value):
        result = self.base(value)
        if self.role not in self.down:
            return result
        update = F.linear(
            F.linear(value.float(), self.down[self.role]), self.up[self.role]
        )
        return result + update.to(result.dtype)


class DistillationRoles:
    def __init__(self, dit, rank, blocks, *, critic_blocks=None):
        critic_blocks = blocks if critic_blocks is None else critic_blocks
        depth = len(dit.blocks)
        if rank < 1 or not (0 <= blocks <= depth and 0 <= critic_blocks <= depth):
            raise ValueError(
                "Expected positive adapter rank and a valid number of adapted blocks"
            )
        dit.requires_grad_(False).eval()
        self.layers = {}
        for index in range(depth - max(blocks, critic_blocks), depth):
            names = tuple(
                name
                for name, coverage in (("student", blocks), ("critic", critic_blocks))
                if index >= depth - coverage
            )
            self._insert(dit, f"blocks.{index}.self_attn.o", rank, names)
            self._insert(dit, f"blocks.{index}.ffn.2", rank, names)
        self._insert(dit, "head.head", rank, ("student", "critic"))

    def _insert(self, dit, path, rank, names):
        parents, name = path.rsplit(".", 1)
        parent = dit.get_submodule(parents)
        layer = RoleLinear(getattr(parent, name), rank, names)
        setattr(parent, name, layer)
        self.layers[path] = layer

    def select(self, role):
        for layer in self.layers.values():
            layer.role = role

    def parameters(self, role):
        return [
            param
            for layer in self.layers.values()
            if role in layer.down
            for param in (layer.down[role], layer.up[role])
        ]

    def state(self, role):
        return {
            path: {
                "down": layer.down[role].detach().cpu(),
                "up": layer.up[role].detach().cpu(),
            }
            for path, layer in self.layers.items()
            if role in layer.down
        }

    @torch.no_grad()
    def restore(self, role, state, *, allow_extra_projections=False):
        targets = {path for path, layer in self.layers.items() if role in layer.down}
        # A wider critic can preserve the initial weights of the shared projections.
        if state.keys() != targets and not (
            allow_extra_projections and state.keys() <= targets
        ):
            raise ValueError("Adapter projections do not match the checkpoint")
        for path, weights in state.items():
            layer = self.layers[path]
            if (
                layer.down[role].shape != weights["down"].shape
                or layer.up[role].shape != weights["up"].shape
            ):
                raise ValueError(f"Adapter shape mismatch for {role} {path}")
            layer.down[role].copy_(weights["down"])
            layer.up[role].copy_(weights["up"])


def flow_to_clean(noisy, flow, sigma):
    return noisy.float() - sigma * flow.float()
