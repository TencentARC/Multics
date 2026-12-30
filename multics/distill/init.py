"""Fit four-step student adapters to causal teacher ODE endpoints on one GPU."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from .adapters import DistillationRoles, flow_to_clean
from .loader import load_hier_pipeline
from .rollout import SIGMAS
from .runtime import Distributed, adapter_step, dataset_for, model_args, sha256
from .streaming import CausalStream, LatentScene


def cli():
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Model options: --checkpoint PATH --hparams PATH --dataset_path ROOT "
        "--config configs/distill.yaml --seed 0",
    )
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--teacher-sha")
    parser.add_argument(
        "--train-cases",
        type=int,
        nargs="+",
        help="Ordered case IDs, or zero-based positions without a case_id column. Default: first four clips.",
    )
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument(
        "--rollout-blocks",
        type=int,
        default=3,
        help="Sample a target uniformly from this many initial blocks.",
    )
    parser.add_argument("--ode-substeps", type=int, default=6)
    parser.add_argument("--student-lr", type=float, default=1e-4)
    opts, remaining = parser.parse_known_args()
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("Run initialization once on one GPU")
    if min(opts.warmup_steps, opts.rollout_blocks, opts.ode_substeps) < 1:
        parser.error("Step and block counts must be positive")
    if not math.isfinite(opts.student_lr) or opts.student_lr <= 0:
        parser.error("Expected a finite positive student learning rate")
    args = model_args(remaining, opts.train_csv)
    if args.precomputed_consecutive_rows != 1:
        parser.error("Use one synchronized clip per CSV row")
    return opts, args


def select_cases(dataset, requested):
    """Resolve case IDs after filtering, preserving the requested training order."""
    table = dataset.metadata
    positions = {}
    for pos, row in enumerate(dataset.sample_start_rows):
        case = int(table.iloc[row]["case_id"]) if "case_id" in table else row
        if case in positions:
            raise ValueError(f"Duplicate case ID {case}")
        positions[case] = pos
    cases = list(positions)[:4] if requested is None else requested
    if not cases or set(cases) - positions.keys():
        raise ValueError("Missing initialization cases in the training CSV")
    return [(case, positions[case]) for case in cases]


@torch.no_grad()
def prefix_stream(pipe, roles, scene, start, role):
    # The ODE stage warms the anchor and commits clean history. Self Forcing
    # uses its own cold-start stream and student-generated history instead.
    roles.select(role)
    stream = CausalStream(pipe, scene.latents[:, :, :1], scene.context)
    block = pipe.num_frame_per_block
    stream.warm_anchor(scene.conditions(0, 1, pipe.local_attn_size, block))
    for offset in range(0, start, block):
        cond = scene.conditions(offset, block, pipe.local_attn_size, block)
        stream.commit(scene.latents[:, :, offset : offset + block], cond)
    return stream


def endpoint_loss(pipe, roles, scene, rng, target_block, substeps):
    """Regress one student prediction to a frozen teacher's Euler endpoint."""
    block = pipe.num_frame_per_block
    start = target_block * block
    cond = scene.conditions(start, block, pipe.local_attn_size, block)
    clean = scene.latents[:, :, start : start + block]
    index = int(torch.randint(len(SIGMAS), (), generator=rng, device=pipe.device))
    sigma = SIGMAS[index]
    noise = torch.randn(
        clean.shape, device=clean.device, dtype=clean.dtype, generator=rng
    )
    noisy = (1 - sigma) * clean + sigma * noise
    with torch.no_grad():
        teacher = prefix_stream(pipe, roles, scene, start, "teacher")
        target = teacher.anchored(noisy)
        delta = -sigma / substeps
        for step in range(substeps):
            flow = teacher.flow(target, sigma + step * delta, cond)
            target = teacher.anchored(target + delta * flow)
        del teacher
    student = prefix_stream(pipe, roles, scene, start, "student")
    flow = student.flow(noisy, sigma, cond)
    predicted = flow_to_clean(student.anchored(noisy), flow, sigma)
    skip = 1 if start == 0 else 0
    return F.mse_loss(predicted[:, :, skip:], target[:, :, skip:].float())


def run(opts, args, cluster):
    teacher_sha = sha256(args.ckpt_path)
    if opts.teacher_sha and teacher_sha != opts.teacher_sha:
        raise ValueError("Teacher checksum mismatch")
    if opts.run_dir.exists() and any(opts.run_dir.iterdir()):
        raise FileExistsError(f"Use an empty initialization directory: {opts.run_dir}")
    torch.manual_seed(args.seed)
    data = dataset_for(args, opts.train_csv, lazy_grouping=True)
    cases = select_cases(data, opts.train_cases)
    pipe = load_hier_pipeline(
        args, device=cluster.device, dtype=torch.bfloat16, load_vae=False
    )
    roles = DistillationRoles(pipe.dit, 16, 4)
    params = roles.parameters("student")
    optimizer = torch.optim.AdamW(
        params, lr=opts.student_lr, betas=(0.0, 0.999), weight_decay=0.01
    )
    rng = torch.Generator(device=pipe.device).manual_seed(args.seed)
    opts.run_dir.mkdir(parents=True, exist_ok=True)
    with (opts.run_dir / "metrics.jsonl").open("x") as log:
        for turn in range(opts.warmup_steps):
            case, pos = cases[turn % len(cases)]
            scene = LatentScene.from_row(data[pos], pipe)
            count = min(
                opts.rollout_blocks, scene.latents.shape[2] // pipe.num_frame_per_block
            )
            target = int(torch.randint(count, (), generator=rng, device=pipe.device))
            loss, norm = adapter_step(
                cluster,
                optimizer,
                params,
                lambda scene=scene, target=target: endpoint_loss(
                    pipe, roles, scene, rng, target, opts.ode_substeps
                ),
            )
            event = {
                "phase": "causal_ode_init",
                "step": turn + 1,
                "case": case,
                "blocks": target + 1,
                "loss": loss,
                "grad_norm": norm,
            }
            line = json.dumps(event, allow_nan=False)
            print(line, flush=True)
            print(line, file=log, flush=True)

    # DMD starts at step zero with fresh optimizers. Export only the adapter
    # tensors and compatibility metadata, never local paths or sample IDs.
    state = {
        "step": 0,
        "rank": 16,
        "adapter_blocks": 4,
        "base_checkpoint": teacher_sha,
        "student": roles.state("student"),
        "critic": roles.state("critic"),
    }
    tmp = opts.run_dir / "initialized.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(opts.run_dir / "initialized.pt")


def main():
    os.environ["WAN_HIER_INFER_KERNEL"] = "sdpa"
    opts, args = cli()
    run(opts, args, Distributed())


if __name__ == "__main__":
    main()
