"""Check the ODE update, step-zero export and handoff to a wider DMD critic."""

import copy
import json
import sys
from types import SimpleNamespace as NS

import pandas as pd
import pytest
import torch
from distill_fixture import make_pipe, make_scene

from multics.distill import init
from multics.distill.adapters import DistillationRoles
from multics.distill.runtime import sha256
from multics.distill.self_forcing import SelfForcingTrainer, install_checkpoints
from multics.distill.train import load_initialization


def test_ordered_selection():
    data = NS(
        metadata=pd.DataFrame({"case_id": [55, 10, 35]}), sample_start_rows=[0, 2]
    )
    assert init.select_cases(data, [35, 55]) == [(35, 1), (55, 0)]
    with pytest.raises(ValueError, match="Missing"):
        init.select_cases(data, [10])
    data.metadata["case_id"] = 10
    with pytest.raises(ValueError, match="Duplicate"):
        init.select_cases(data, [10])


@pytest.mark.parametrize("target", [0, 2])
def test_endpoint_gradient(monkeypatch, target):
    monkeypatch.setenv("WAN_HIER_INFER_KERNEL", "sdpa")
    torch.manual_seed(11)
    pipe = make_pipe()
    scene = make_scene(per_player=True)
    roles = DistillationRoles(pipe.dit, 16, 1)
    calls = []
    flow = init.CausalStream.flow

    def track(stream, x, sigma, cond):
        calls.append((stream.start, sigma, torch.is_grad_enabled()))
        return flow(stream, x, sigma, cond)

    monkeypatch.setattr(init.CausalStream, "flow", track)
    loss = init.endpoint_loss(
        pipe, roles, scene, torch.Generator().manual_seed(0), target, 6
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert sum(p.grad.abs().sum() for p in roles.parameters("student")) > 0
    assert all(p.grad is None for p in roles.parameters("critic"))
    assert all(p.grad is None for p in pipe.dit.parameters() if not p.requires_grad)
    # Each role warms the anchor and commits exactly the clean prefix.
    prefix = [(0, 0, False)] + [(3 * i, 0, False) for i in range(target)]
    sigma = calls[-1][1]
    assert calls == prefix + [
        (target * 3, sigma + i * (-sigma / 6), False) for i in range(6)
    ] + prefix + [(target * 3, sigma, True)]


def test_init_to_training(tmp_path, monkeypatch):
    monkeypatch.setenv("WAN_HIER_INFER_KERNEL", "sdpa")
    monkeypatch.setenv("WORLD_SIZE", "1")
    base = tmp_path / "model.ckpt"
    base.write_bytes(b"teacher")
    out = tmp_path / "ode"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "init",
            "--checkpoint",
            str(base),
            "--dataset_path",
            str(tmp_path),
            "--train-csv",
            str(tmp_path / "train.csv"),
            "--run-dir",
            str(out),
            "--train-cases",
            "3",
            "1",
            "4",
            "2",
        ],
    )
    opts, args = init.cli()
    torch.manual_seed(12)
    pipe = make_pipe(window=21, depth=5)
    fresh = copy.deepcopy(pipe)
    scene = make_scene(per_player=True)
    data = NS(
        metadata=pd.DataFrame({"case_id": [1, 2, 3, 4, 5]}), sample_start_rows=range(5)
    )

    class Examples:
        metadata = data.metadata
        sample_start_rows = data.sample_start_rows

        def __getitem__(self, index):
            return scene

    monkeypatch.setattr(init, "dataset_for", lambda *a, **kw: Examples())
    monkeypatch.setattr(init, "load_hier_pipeline", lambda *a, **kw: pipe)
    monkeypatch.setattr(init.LatentScene, "from_row", lambda row, pipe: row)
    cluster = NS(world=1, device="cpu", checked=lambda name, fn: fn())
    init.run(opts, args, cluster)
    rows = [
        json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()
    ]
    assert [r["case"] for r in rows] == [3, 1, 4, 2]
    assert all(1 <= r["blocks"] <= 3 and r["grad_norm"] > 0 for r in rows)
    path = out / "initialized.pt"
    state = load_initialization(path, sha256(base))
    assert set(state) == {
        "student",
        "critic",
        "step",
        "rank",
        "adapter_blocks",
        "base_checkpoint",
    }
    assert state["step"] == 0
    assert len(state["student"]) == len(state["critic"]) == 9
    assert any(x["up"].any() for x in state["student"].values())
    assert all(not x["up"].any() for x in state["critic"].values())
    roles = DistillationRoles(fresh.dit, 16, 4, critic_blocks=5)
    roles.restore("student", state["student"])
    roles.restore("critic", state["critic"], allow_extra_projections=True)
    torch.testing.assert_close(roles.state("student"), state["student"], rtol=0, atol=0)
    assert len(roles.state("critic")) == 11
    install_checkpoints(fresh.dit)
    trainer = SelfForcingTrainer(
        fresh, roles, torch.zeros_like(scene.context), torch.Generator().manual_seed(9)
    )
    for role in ("critic", "student"):
        fresh.dit.zero_grad(set_to_none=True)
        loss, _ = getattr(trainer, role + "_loss")(scene)
        roles.select(role)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in roles.parameters(role))
    with pytest.raises(ValueError, match="SHA-256"):
        load_initialization(path, "wrong")
    with pytest.raises(FileExistsError):
        init.run(opts, args, cluster)
