"""Regression gates for mutable streaming KV and all-position supervision."""

import copy

import pytest
import torch

from multics.distill.adapters import DistillationRoles
from multics.distill.losses import student_loss
from multics.distill.self_forcing import install_checkpoints, rollout


pytest_plugins = ["distill_fixture"]


@pytest.mark.parametrize("exit_index", [0, 3])
def test_checkpoint_matches_eager_across_eviction(example, exit_index):
    pipe, scene = example
    adapters = DistillationRoles(pipe.dit, 16, 1, critic_blocks=2)
    with torch.no_grad():
        for layer in adapters.layers.values():
            for p in layer.up.values():
                p.normal_(std=0.01)
    adapters.select("student")
    install_checkpoints(pipe.dit)
    reference = copy.deepcopy(pipe)
    for block in reference.dit.blocks:
        block.checkpoint_fn = lambda fn, *a, **kw: fn(*a, **kw)

    def run(model):
        rng = torch.Generator().manual_seed(7)
        return rollout(model, scene, rng, grad=True, exit_index=exit_index)

    want, got = run(reference), run(pipe)
    torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
    got.square().mean().backward()
    want.square().mean().backward()
    reference_params = dict(reference.dit.named_parameters())
    for name, p in pipe.dit.named_parameters():
        expected = reference_params[name].grad
        if expected is None:
            assert p.grad is None
        else:
            torch.testing.assert_close(p.grad, expected, atol=2e-6, rtol=2e-4)


def test_all_chunks_and_no_history_gradient(example):
    pipe, scene = example
    adapters = DistillationRoles(pipe.dit, 16, 1, critic_blocks=2)
    adapters.select("student")
    install_checkpoints(pipe.dit)
    heads = []

    def capture(module, inputs, output):
        if output.requires_grad:
            output.retain_grad()
            heads.append(output)

    handle = pipe.dit.head.register_forward_hook(capture)
    output = rollout(
        pipe, scene, torch.Generator().manual_seed(2), grad=True, exit_index=2
    )
    assert len(heads) == scene.latents.shape[2] // 3
    # The last chunk's loss cannot backpropagate to earlier generated outputs.
    output[:, :, -3:].square().mean().backward(retain_graph=True)
    assert all(h.grad is None or h.grad.abs().sum() == 0 for h in heads[:-1])
    assert heads[-1].grad.abs().sum() > 0
    for h in heads:
        h.grad = None
    loss, _ = student_loss(
        output.unsqueeze(0),
        torch.zeros_like(output).unsqueeze(0),
        torch.ones_like(output).unsqueeze(0),
    )
    loss.backward()
    assert all(h.grad.abs().sum() > 0 for h in heads)
    handle.remove()
