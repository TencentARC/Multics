"""Generate four-player clips with a matching base checkpoint and student adapter."""

import argparse
import csv
import os
from pathlib import Path

import torch
from torch import distributed as dist

from .adapters import DistillationRoles
from .evaluation import evaluate
from .loader import load_hier_pipeline
from .result_manifest import csv_prefix_indices, source_identifiers
from .result_video import video_inventory
from .rollout import SIGMAS, inference_blocks
from .runtime import (
    Distributed,
    dataset_for,
    match_id,
    model_args,
    sha256,
    validation_samples,
    write_json,
)
from .streaming import LatentScene


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Model options: --checkpoint PATH --hparams PATH --dataset_path ROOT "
        "--wan_model_root ROOT --config configs/distill.yaml. See docs/DISTILLATION.md.",
    )
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument(
        "--realtime",
        action="store_true",
        help="Generate one scene on eight GPUs with four dedicated decoders",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="With --realtime, measure generation without exporting videos",
    )
    parallel.add_argument(
        "--player-parallel",
        action="store_true",
        help="Use all ranks for a single four-player world",
    )
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument(
        "--source-csv",
        type=Path,
        help="Original unfiltered CSV, used for video row IDs",
    )
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--step", type=int, help="Require this student step")
    parser.add_argument("--teacher-sha")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument(
        "--selection",
        choices=("heldout-balanced", "csv-first", "csv-rows"),
        default="csv-first",
        help="csv-first uses the original test CSV prefix without shuffling or filtering",
    )
    parser.add_argument(
        "--source-rows",
        type=int,
        nargs="+",
        help="Original test CSV row indices, in requested order",
    )
    opts, model_argv = parser.parse_known_args()
    if opts.benchmark_only and not opts.realtime:
        parser.error("--benchmark-only requires --realtime")
    if opts.realtime and (
        int(os.getenv("WORLD_SIZE", "1")) != 8
        or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != 8
    ):
        parser.error("--realtime requires one node with NPROC_PER_NODE=8")
    if opts.selection == "heldout-balanced" and opts.train_csv is None:
        parser.error("--train-csv is required for heldout-balanced selection")
    if opts.selection == "csv-rows" and (
        not opts.source_rows
        or len(opts.source_rows) != opts.count
        or len(set(opts.source_rows)) != opts.count
        or min(opts.source_rows) < 0
    ):
        parser.error("csv-rows requires --count distinct nonnegative --source-rows")
    os.environ["WAN_HIER_INFER_KERNEL"] = "sdpa"
    args = model_args(model_argv, opts.val_csv)
    if opts.realtime and (
        args.seed != 0
        or args.hier_group_format != "membership"
        or args.hier_no_local_hub
    ):
        parser.error("--realtime requires seed 0, membership groups and local hubs")
    if opts.player_parallel and (
        int(os.environ.get("WORLD_SIZE", "1")) not in (4, 8)
        or opts.selection != "csv-first"
        or args.seed != 0
    ):
        parser.error(
            "--player-parallel requires 4 or 8 ranks, csv-first, seed 0 and local output"
        )
    if (
        opts.count < 1
        or args.num_players != 4
        or args.precomputed_consecutive_rows != 1
    ):
        parser.error("Select a positive count of four-player clips, one per CSV row")

    cluster = Distributed()
    try:
        run(opts, args, cluster)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(opts, args, cluster):
    def read_inputs():
        actual = sha256(args.ckpt_path)
        opts.teacher_sha = opts.teacher_sha or actual
        if opts.teacher_sha != actual:
            raise ValueError("Teacher SHA-256 mismatch")
        state = torch.load(opts.student, map_location="cpu", weights_only=True)
        if opts.step is None:
            opts.step = state["step"]
        if state["step"] != opts.step or state["base_checkpoint"] != opts.teacher_sha:
            raise ValueError("Student step or base checkpoint SHA-256 mismatch")
        testing = dataset_for(args, opts.val_csv, lazy_grouping=True)
        with (opts.source_csv or opts.val_csv).open(newline="") as handle:
            source = list(csv.DictReader(handle))
        identities = source_identifiers(
            testing.metadata.to_dict("records"), source, args.num_players
        )
        if opts.selection in ("csv-first", "csv-rows"):
            if opts.selection == "csv-first":
                indices = csv_prefix_indices(identities, opts.count)
            else:
                lookup = {item["source_row"]: i for i, item in enumerate(identities)}
                indices = [lookup[row] for row in opts.source_rows]
            for index in indices:
                match_id(testing.metadata.iloc[index], args.num_players)
            cases = indices
            available = len(testing.metadata)
        else:
            training = dataset_for(args, opts.train_csv, lazy_grouping=True)
            cases, available = validation_samples(
                training, testing, args.num_players, opts.count, args.seed
            )
        if len(cases) != opts.count or len(testing) != len(testing.metadata):
            raise ValueError("Cannot select the requested count of aligned CSV rows")
        return state, testing, cases, available, identities

    state, testing, cases, available, identities = cluster.checked(
        "batch inference inputs", read_inputs
    )

    def prepare_output():
        if opts.run_dir.exists() and any(opts.run_dir.iterdir()):
            raise FileExistsError(
                f"Use an empty inference output directory: {opts.run_dir}"
            )
        opts.run_dir.mkdir(parents=True, exist_ok=True)

    cluster.primary("prepare inference output", prepare_output)
    if opts.player_parallel or opts.realtime:
        for offset in range(0, cluster.world, 2):
            if cluster.rank in (offset, offset + 1):
                pipe = load_hier_pipeline(
                    args, device=cluster.device, dtype=torch.bfloat16, load_vae=True
                )
            dist.barrier()
    else:
        pipe = cluster.checked(
            "load student base and VAE",
            lambda: load_hier_pipeline(
                args,
                device=cluster.device,
                dtype=torch.bfloat16,
                load_vae=True,
            ),
        )
    if (
        state.get("schema") != "multics.self_forcing_adapter.v1"
        or state.get("inference_cache") != "cold_first_block"
        or tuple(state["sigmas"]) != (*SIGMAS, 0.0)
        or (state["rank"], state["adapter_blocks"]) != (16, 4)
    ):
        raise ValueError("Expected a four-step rank-16 Self Forcing student")
    roles = DistillationRoles(pipe.dit, state["rank"], state["adapter_blocks"])
    roles.restore("student", state["student"])
    pipe.dit.eval()
    pipe.vae.eval()
    rollout_fn = inference_blocks
    del state["student"]

    def local():
        if opts.realtime or opts.player_parallel:
            if opts.realtime:
                from .realtime import render_batch
            else:
                from .parallel_export import render_batch

            return render_batch(
                opts, args, pipe, roles, state, testing, cases, identities, cluster
            )
        results = []
        for index in cases[cluster.rank :: cluster.world]:
            print(
                f"rank={cluster.rank} START source_row={identities[index]['source_row']}",
                flush=True,
            )
            scene = LatentScene.from_row(testing[index], pipe)
            blocks = len(scene.labels) // pipe.num_frame_per_block
            folder = opts.run_dir
            output_index = identities[index]["output_index"]
            tag = f"student-step{opts.step:06d}"
            result = evaluate(
                pipe,
                roles,
                scene,
                state["sigmas"],
                blocks,
                args.seed,
                folder,
                tag,
                role="student",
                fps=args.grid_fps,
                decode=True,
                save_latents=False,
                output_index=output_index,
                rollout_fn=rollout_fn,
            )
            if args.target_rgb_frames != result["rgb_frames"]:
                raise RuntimeError("Unexpected generated frame count")
            files = video_inventory(
                folder,
                output_index,
                args.num_players,
                args.target_rgb_frames,
                args.grid_fps,
            )
            write_json(
                folder / f"video{output_index}_metadata.json",
                {**result, **identities[index], "filtered_row": index, "files": files},
            )
            results.append(
                {
                    **result,
                    **identities[index],
                    "row": index,
                    "video": files[-1]["path"],
                    "files": files,
                }
            )
            print(
                f"rank={cluster.rank} DONE video{output_index} ({len(results)} local samples)",
                flush=True,
            )
        return results

    rank_results = cluster.gather(
        cluster.checked("render and verify held-out clips", local)
    )

    def record():
        rows = {row["row"]: row for subset in rank_results for row in subset}
        if sum(map(len, rank_results)) != opts.count or set(rows) != set(cases):
            raise RuntimeError(
                "Inference did not produce exactly one sample per selected row"
            )
        report = {
            "schema": "multics.realtime-benchmark/v1"
            if opts.realtime and opts.benchmark_only
            else "wan-inference-results/v1",
            "metadata_file": "metadata.csv",
            "checkpoint_step": opts.step,
            "teacher_sha": opts.teacher_sha,
            "num_samples": len(rows),
            "selection": opts.selection,
            "available_rows": available,
            "num_players": args.num_players,
            "fps": args.grid_fps,
            "world_size": cluster.world,
            "samples": [rows[index] for index in cases],
        }
        if opts.selection == "heldout-balanced":
            report["heldout_rows"] = available
        if opts.realtime:
            from .realtime import summarize

            timing = summarize(report["samples"])
            report.update(
                parallelism="player-async-vae",
                dit_ranks=4,
                vae_ranks=4,
                benchmark_only=opts.benchmark_only,
                warmup_blocks=8,
                seed=args.seed,
                resolution=[640, 352],
                dtype="bf16",
                timing_scope="synchronized four-player timeline through CPU delivery, excluding encoding and file I/O",
                timing=timing,
                torch_version=torch.__version__,
                student_sha=sha256(opts.student),
            )
            print(
                f"Four-player generation {timing['synchronized_video_fps']:.3f} FPS, "
                f"steady {timing['steady_fps']:.3f} FPS, first 9 frames {timing['first_9_seconds']:.3f} s",
                flush=True,
            )
        if opts.player_parallel:
            report.update(
                parallelism="player-spatial",
                spatial_shards_per_player=cluster.world // 4,
                source_rows=[item["source_row"] for item in report["samples"]],
            )
        write_json(opts.run_dir / "summary.json", report)
        write_json(opts.run_dir / "inference_manifest.json", report)
        # Export only numeric identities of rendered rows. Never copy source metadata.
        with (opts.run_dir / "metadata.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["source_row", "output_index"])
            writer.writeheader()
            for index in cases:
                writer.writerow(identities[index])
        write_json(opts.run_dir / "complete.json", report)
        print(f"Verified {len(rows)} four-player samples", flush=True)

    cluster.primary("record batch inference", record)


if __name__ == "__main__":
    main()
