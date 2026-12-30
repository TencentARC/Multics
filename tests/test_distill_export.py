"""Check selection, video layout and metadata for both inference paths."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from multics.distill import infer, parallel_export, result_video, streaming
from multics.distill.result_manifest import csv_prefix_indices, source_identifiers


def test_csv_selection():
    rows = [{f"video_path{p}": f"{i}/{p}" for p in range(1, 5)} for i in range(3)]
    ids = source_identifiers(rows, rows, 4)
    assert csv_prefix_indices(ids, 2) == [0, 1]
    for invalid in (ids[1:], ids[::-1], ids[:1]):
        with pytest.raises(ValueError):
            csv_prefix_indices(invalid, 2)
    assert source_identifiers(rows[::-1], rows, 4) == [
        {"source_row": i, "output_index": i} for i in (2, 1, 0)
    ]
    with pytest.raises(ValueError):
        source_identifiers(rows, rows + rows[:1], 4)


def test_comparison_grid():
    frames = np.arange(1, 9, dtype=np.uint8)[:, None, None, None]
    images = np.broadcast_to(frames, (8, 1, 1, 3))
    grid = result_video.frame_grid(images[:4], images[4:])
    expected = [[1, 0, 2, 0, 3, 0, 4], [0] * 7, [5, 0, 6, 0, 7, 0, 8]]
    np.testing.assert_array_equal(
        grid, np.repeat(np.array(expected)[:, :, None], 3, axis=2)
    )


@pytest.fixture
def export_inputs(monkeypatch, tmp_path):
    """Two input rows and a minimal student checkpoint without a GPU model."""
    source = tmp_path / "inputs.csv"
    rows = pd.DataFrame({"case_id": [42, 81], "caption": "private caption"})
    for p in range(1, 5):
        rows[f"video_path{p}"] = [f"match_id=private-{i}/p{p}" for i in rows.case_id]
    rows.to_csv(source, index=False)
    dataset = MagicMock(metadata=rows)
    dataset.__len__.return_value = len(rows)
    monkeypatch.setattr(infer, "dataset_for", lambda *a, **kw: dataset)

    base = tmp_path / "hparams.yaml"
    base.write_text("dataset: private-path")
    student = tmp_path / "student.pt"
    state = {
        "step": 123,
        "base_checkpoint": infer.sha256(base),
        "student": {},
        "rank": 16,
        "adapter_blocks": 4,
        "schema": "multics.self_forcing_adapter.v1",
        "inference_cache": "cold_first_block",
        "sigmas": (*infer.SIGMAS, 0.0),
    }
    torch.save(state, student)
    pipe = MagicMock(device="cpu", num_frame_per_block=3)
    monkeypatch.setattr(infer, "load_hier_pipeline", lambda *a, **kw: pipe)
    monkeypatch.setattr(infer, "DistillationRoles", MagicMock())
    z = torch.zeros(4, 48, 3, 2, 2)
    scene = SimpleNamespace(labels=torch.zeros(3, 4), latents=z)
    monkeypatch.setattr(infer.LatentScene, "from_row", lambda *a: scene)

    return source, base, student, z


@pytest.mark.parametrize("parallel,row,case", [(False, 1, 81), (True, 0, 42)])
def test_inference_export(monkeypatch, tmp_path, export_inputs, parallel, row, case):
    """Use real selection and manifests, encoding a tiny clip on the serial path."""
    source, base, student, z = export_inputs
    if parallel:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
        monkeypatch.setattr(infer.dist, "barrier", lambda: None)
        cp = SimpleNamespace(rank=0, shards=1, size=4)
        monkeypatch.setattr(parallel_export, "PlayerParallel", lambda *a: cp)
        monkeypatch.setattr(
            parallel_export, "render", lambda *a: (([], []), {"rollout_seconds": 1})
        )
        monkeypatch.setattr(parallel_export, "WanResultWriter", MagicMock())
        monkeypatch.setattr(
            parallel_export,
            "video_inventory",
            lambda *a: [{"path": "video42_grid.mp4"}],
        )
    else:
        pixels = torch.zeros(4, 3, 9, 32, 48)
        reference = np.zeros((9, 4, 32, 48, 3), dtype=np.uint8)
        monkeypatch.setattr(infer, "inference_blocks", lambda *a, **kw: [z])
        monkeypatch.setattr(
            streaming, "decode_video_blocks", lambda vae, blocks: zip(blocks, [pixels])
        )
        monkeypatch.setattr(result_video, "decode_reference", lambda *a: reference)

    folder = tmp_path / "out"
    cluster = SimpleNamespace(
        rank=0,
        world=4 if parallel else 1,
        device="cpu",
        checked=lambda _, fn: fn(),
        primary=lambda _, fn: fn(),
        gather=lambda v: [v],
    )
    args = SimpleNamespace(
        ckpt_path=base,
        hparams=base,
        num_players=4,
        seed=0,
        grid_fps=20,
        target_rgb_frames=165 if parallel else 9,
    )
    opts = SimpleNamespace(
        run_dir=folder,
        player_parallel=parallel,
        realtime=False,
        teacher_sha=None,
        step=None,
        student=student,
        val_csv=source,
        source_csv=None,
        count=1,
        selection="csv-first" if parallel else "csv-rows",
        source_rows=[row],
    )
    infer.run(opts, args, cluster)

    assert (folder / "metadata.csv").read_text().splitlines() == [
        "source_row,output_index",
        f"{row},{case}",
    ]
    assert not (folder / "train_hparams.yaml").exists()
    assert not (folder / "run_stamp.env").exists()
    summary = json.loads((folder / "complete.json").read_text())
    assert summary["checkpoint_step"] == 123
    for name in ("summary", "inference_manifest", "complete", f"video{case}_metadata"):
        text = (folder / f"{name}.json").read_text()
        assert "private" not in text
        data = json.loads(text)
        if "samples" in data:
            (data,) = data["samples"]
        assert data["tag"] == "student-step000123"
        assert data["output_index"] == case and "match" not in data
    if not parallel:
        sample = summary["samples"][0]
        assert sample["output_schema"] == "wan-inference-results/v1"
        files = sample["files"]
        assert len(files) == len(list(folder.glob("*.mp4"))) == 5
        assert files[0]["path"] == "video81_player01.mp4"
        assert files[0]["size"] == [48, 32] and files[-1]["size"] == [208, 80]


@pytest.mark.parametrize("benchmark_only", [True, False])
def test_realtime_manifest(export_inputs, tmp_path, monkeypatch, benchmark_only):
    """Only the first decoder owns the per-scene records."""
    from multics.distill import realtime

    source, base, student, _ = export_inputs
    monkeypatch.setattr(infer.dist, "barrier", lambda: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda *a, **kw: pytest.fail("device name queried"),
    )

    def render(opts, args, pipe, roles, state, testing, cases, ids, cluster):
        assert cases == [1, 0] and opts.benchmark_only is benchmark_only
        return [
            dict(
                row=i,
                **ids[i],
                rollout_seconds=5 + 5 * i,
                steady_seconds=3 + i,
                first_9_seconds=1,
                peak_gib=20,
            )
            for i in cases
        ]

    monkeypatch.setattr(realtime, "render_batch", render)
    cluster = SimpleNamespace(
        rank=0,
        world=8,
        device="cpu",
        checked=lambda _, fn: fn(),
        primary=lambda _, fn: fn(),
        gather=lambda v: [[], [], [], [], v, [], [], []],
    )
    opts = SimpleNamespace(
        realtime=True,
        benchmark_only=benchmark_only,
        player_parallel=False,
        run_dir=tmp_path / "out",
        teacher_sha=None,
        step=None,
        student=student,
        val_csv=source,
        source_csv=None,
        count=2,
        selection="csv-rows",
        source_rows=[1, 0],
    )
    infer.run(
        opts,
        SimpleNamespace(ckpt_path=base, num_players=4, grid_fps=20, seed=0),
        cluster,
    )
    report = json.loads((opts.run_dir / "complete.json").read_text())
    assert report["timing"]["synchronized_video_fps"] == 330 / 15
    assert report["timing"]["steady_fps"] == 144 / 7
    assert [x["source_row"] for x in report["samples"]] == [1, 0]
    for name in ("summary", "inference_manifest", "complete"):
        text = (opts.run_dir / f"{name}.json").read_text()
        assert "private" not in text and str(tmp_path) not in text
        data = json.loads(text)
        assert data["world_size"] == 8
        assert "gpu" not in data and "device_name" not in data
        assert data["benchmark_only"] is benchmark_only
    if benchmark_only:
        assert not list(opts.run_dir.glob("*.mp4"))
