"""Train a four-step student with all-position Self Forcing and a detached history cache."""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .adapters import DistillationRoles
from .loader import load_hier_pipeline
from .runtime import (
    Distributed,
    SampleStream,
    adapter_step,
    dataset_for,
    model_args,
    sha256,
    source_digest,
    validation_samples,
    write_json,
)
from .self_forcing import SelfForcingTrainer, install_checkpoints, rollout
from .streaming import LatentScene

SCHEMA = "multics.self_forcing_adapter.v1"


def cli():
    p = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Model options: --checkpoint PATH --hparams PATH --dataset_path ROOT "
        "--wan_model_root ROOT --config configs/distill.yaml. See docs/DISTILLATION.md.",
    )
    for name in ("train-csv", "val-csv", "run-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--teacher-sha", help="Expected SHA-256 of the base checkpoint")
    p.add_argument(
        "--resume", type=Path, help="Trusted local training.pt from this run"
    )
    p.add_argument(
        "--init-student",
        type=Path,
        help="Optional step-zero rank-16 adapter initialization",
    )
    p.add_argument("--student-steps", type=int, default=1000)
    p.add_argument("--critic-steps", type=int, default=3)
    p.add_argument("--student-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=2e-4)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=50)
    opts, remaining = p.parse_known_args()
    if min(opts.student_steps, opts.critic_steps, opts.save_every, opts.eval_every) < 1:
        p.error("Counts must be positive")
    return opts, model_args(remaining, opts.train_csv)


def load_initialization(path, teacher_sha):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["step"], state["rank"], state["adapter_blocks"]) != (0, 16, 4):
        raise ValueError("Expected a step-zero rank-16 initialization for four blocks")
    if state.get("base_checkpoint") != teacher_sha:
        raise ValueError("Initialization and teacher SHA-256 mismatch")
    if not state.get("student") or not state.get("critic"):
        raise ValueError("Initialization requires student and critic adapters")
    return state


def run(opts, args, cluster):
    if (args.num_players, args.target_rgb_frames, args.local_attn_size) != (4, 165, 21):
        raise ValueError("Expected four players, 165 RGB frames, 21-latent attention")

    def prepare():
        if not opts.resume and opts.run_dir.exists() and any(opts.run_dir.iterdir()):
            raise FileExistsError(f"Use an empty training directory: {opts.run_dir}")
        opts.run_dir.mkdir(parents=True, exist_ok=True)

    cluster.primary("prepare training directory", prepare)
    actual = sha256(args.ckpt_path)
    opts.teacher_sha = opts.teacher_sha or actual
    if actual != opts.teacher_sha:
        raise ValueError("Teacher checksum mismatch")
    torch.manual_seed(args.seed)
    initial = (
        load_initialization(opts.init_student, actual) if opts.init_student else None
    )
    training = dataset_for(args, opts.train_csv, lazy_grouping=True)
    testing = dataset_for(args, opts.val_csv, lazy_grouping=True)
    cases, val_count = validation_samples(training, testing, 4, 4, args.seed)
    contract = {
        "schema": SCHEMA,
        "teacher_sha": opts.teacher_sha,
        "init_sha": sha256(opts.init_student) if opts.init_student else None,
        "code_sha": source_digest(),
        "train_sha": sha256(opts.train_csv),
        "val_sha": sha256(opts.val_csv),
        "train_rows": len(training),
        "world_size": cluster.world,
        "global_batch": cluster.world,
        "grad_accum": 1,
        "rank": 16,
        "student_blocks": 4,
        "critic_blocks": 30,
        "seed": args.seed,
        "student_lr": opts.student_lr,
        "critic_lr": opts.critic_lr,
        "critic_steps": opts.critic_steps,
        "grad_clip": 1.0,
        "weight_decay": 0.01,
        "adam_betas": [0.0, 0.999],
        "players": 4,
        "frames": 42,
        "rgb_frames": 165,
        "attention_window": 21,
        "block_size": 3,
        "supervision": "all_generated_positions",
        "history_kv_gradient": False,
        "inference_cache": "cold_first_block",
        "teacher_cfg_reference_scale": 0.0,
        "synced_exit": True,
        "validation_cases": cases,
        "validation_rows": val_count,
    }
    pipe = cluster.checked(
        "load teacher",
        lambda: load_hier_pipeline(
            args, device=cluster.device, dtype=torch.bfloat16, load_vae=False
        ),
    )
    roles = DistillationRoles(pipe.dit, 16, 4, critic_blocks=30)
    if initial is not None:
        roles.restore("student", initial["student"])
        roles.restore("critic", initial["critic"], allow_extra_projections=True)
    del initial
    params = {n: roles.parameters(n) for n in ("student", "critic")}
    if cluster.world > 1:
        for values in params.values():
            for value in values:
                dist.broadcast(value.detach(), src=0)
    install_checkpoints(pipe.dit)
    optimizers = {
        n: torch.optim.AdamW(
            p, lr=getattr(opts, n + "_lr"), betas=(0.0, 0.999), weight_decay=0.01
        )
        for n, p in params.items()
    }
    blank = torch.load(
        args.blank_prompt_emb_path or "asset/blank_string_prompt_emb.pth",
        map_location="cpu",
        weights_only=True,
    )
    if isinstance(blank, dict):
        blank = blank["context"]
    if blank.ndim == 4:
        blank = blank[0]
    rng = torch.Generator(device=cluster.device).manual_seed(args.seed + cluster.rank)
    trainer = SelfForcingTrainer(
        pipe, roles, blank.to(cluster.device, torch.bfloat16), rng
    )
    torch.manual_seed(args.seed + cluster.rank)
    random.seed(args.seed + cluster.rank)
    np.random.seed(args.seed + cluster.rank)
    streams = {
        n: SampleStream(training, cluster.rank, cluster.world, args.seed + i, 0)
        for i, n in enumerate(("student", "critic"))
    }
    step = 0

    def restore(path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["contract"] != contract:
            raise ValueError("Checkpoint contract does not match this run")
        for n in params:
            roles.restore(n, saved[n])
            optimizers[n].load_state_dict(saved["optimizers"][n])
        local = saved["rank_state"][cluster.rank]
        rng.set_state(local["rollout"])
        torch.set_rng_state(local["torch"])
        torch.cuda.set_rng_state(local["cuda"], cluster.device)
        random.setstate(local["python"])
        np.random.set_state(local["numpy"])
        for n, stream in streams.items():
            stream.consumed = local["consumed"][n]
            stream.iterator = None
        if local["consumed"] != {
            "student": saved["step"],
            "critic": saved["step"] * opts.critic_steps,
        }:
            raise ValueError("Checkpoint data cursor mismatch")
        return saved["step"]

    if opts.resume:
        step = restore(opts.resume)
    from torch.utils.tensorboard import SummaryWriter

    writer = (
        SummaryWriter(str(opts.run_dir / "tensorboard")) if cluster.rank == 0 else None
    )

    def log(event):
        if cluster.rank != 0:
            return
        event = {"time": time.time(), **event}
        with (opts.run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")
        print(json.dumps(event, allow_nan=False), flush=True)
        write_json(opts.run_dir / "status.json", event)
        if "step" in event:
            for k, v in event.items():
                if isinstance(v, (int, float)) and k not in ("step", "time"):
                    writer.add_scalar(event["phase"] + "/" + k, v, event["step"])
        writer.flush()

    def save():
        states = cluster.gather(
            {
                "rollout": rng.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(cluster.device),
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "consumed": {n: s.consumed for n, s in streams.items()},
            }
        )

        def primary():
            folder = opts.run_dir / "checkpoints" / f"step{step:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                raise FileExistsError(folder)
            student = {
                "schema": SCHEMA,
                "student": roles.state("student"),
                "rank": 16,
                "adapter_blocks": 4,
                "sigmas": trainer.sigmas,
                "step": step,
                "base_checkpoint": opts.teacher_sha,
                "inference_cache": "cold_first_block",
            }
            torch.save(student, folder / "student.pt")
            torch.save(
                {
                    **student,
                    "critic": roles.state("critic"),
                    "contract": contract,
                    "optimizers": {n: o.state_dict() for n, o in optimizers.items()},
                    "rank_state": states,
                },
                folder / "training.pt",
            )
            hashes = {n: sha256(folder / n) for n in ("student.pt", "training.pt")}
            marker = {
                "step": step,
                "critic_step": step * opts.critic_steps,
                "path": folder.name,
                "sha256": hashes,
                "contract": contract,
            }
            write_json(folder / "complete.json", marker)
            write_json(opts.run_dir / "latest.json", marker)

        cluster.primary("save complete checkpoint", primary)

    @torch.no_grad()
    def validation_body():
        roles.select("student")
        index = cases[cluster.rank % len(cases)]
        scene = LatentScene.from_row(testing[index], pipe)
        generated = rollout(
            pipe,
            scene,
            torch.Generator(device=cluster.device).manual_seed(0),
            grad=False,
            exit_index=3,
        )
        mse = (generated[:, :, 1:] - scene.latents[:, :, 1:].float()).square().mean()
        if not torch.isfinite(mse):
            raise FloatingPointError("Nonfinite validation")
        value = torch.tensor(float(mse), device=cluster.device)
        if cluster.world > 1:
            dist.all_reduce(value)
            value /= cluster.world
        log({"phase": "validation", "step": step, "latent_mse": float(value)})

    def validate():
        # Validation must not move the training RNG between save and resume.
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[cluster.device]):
                validation_body()
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    if cluster.rank == 0:
        import yaml

        (opts.run_dir / "train_hparams.yaml").write_text(
            yaml.safe_dump(
                {
                    **contract,
                    "student_step_limit": opts.student_steps,
                    "save_every": opts.save_every,
                    "trainable_parameters": {
                        n: sum(p.numel() for p in pp) for n, pp in params.items()
                    },
                }
            )
        )
    log({"phase": "started", "step": step, "world_size": cluster.world})
    if not opts.resume:
        validate()
    while step < opts.student_steps:
        begin = time.monotonic()
        for role in ["critic"] * opts.critic_steps + ["student"]:
            update_begin = time.monotonic()
            scene = cluster.checked(
                "read scene",
                lambda role=role: LatentScene.from_row(streams[role].next(), pipe),
            )
            if tuple(scene.latents.shape[:3]) != (4, 48, 42):
                raise ValueError(scene.latents.shape)

            def loss_fn(role=role, scene=scene):
                loss, _ = getattr(trainer, role + "_loss")(scene)
                # Checkpoint recomputation must run the same role as forward.
                roles.select(role)
                return loss

            loss, norm = adapter_step(cluster, optimizers[role], params[role], loss_fn)
            torch.cuda.synchronize()
            log(
                {
                    "phase": role,
                    "step": streams[role].consumed,
                    "student_step": step + (role == "student"),
                    "loss": loss,
                    "grad_norm": norm,
                    "seconds": time.monotonic() - update_begin,
                }
            )
        step += 1
        log(
            {
                "phase": "cycle",
                "step": step,
                "seconds": time.monotonic() - begin,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
        )
        final = step == opts.student_steps
        if step == 1 or step % opts.save_every == 0 or final:
            save()
        if step == 1 or step % opts.eval_every == 0 or final:
            validate()
    log({"phase": "finished", "step": step})
    if writer:
        writer.close()


def main():
    os.environ["WAN_HIER_INFER_KERNEL"] = "sdpa"
    opts, args = cli()
    cluster = Distributed()
    try:
        run(opts, args, cluster)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
