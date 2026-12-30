"""Shared dataset, distributed training and checkpoint helpers."""

import hashlib
import json
import os
import random
from collections import defaultdict
from datetime import timedelta
from pathlib import Path, PurePosixPath

import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from ..data.dataset import PrecomputedLatentDataset


def dataset_for(args, csv_path, *, lazy_grouping=False):
    return PrecomputedLatentDataset(
        args.dataset_path,
        str(csv_path),
        steps_per_epoch=0,
        num_players=args.num_players,
        target_rgb_frames=args.target_rgb_frames,
        blank_prompt_emb_path=args.blank_prompt_emb_path,
        vae_latent_channels=args.vae_latent_channels,
        debug_no_retry=True,
        use_camera_pose=args.use_camera_pose,
        use_group_labels=True,
        num_groups=args.num_groups,
        group_path_column=args.group_path_column,
        group_label_player_ids=args.group_label_player_ids,
        hier_group_mode=args.hier_group_mode,
        hier_group_format=args.hier_group_format,
        num_frame_per_block=args.num_frame_per_block,
        consecutive_rows=args.precomputed_consecutive_rows,
        grouping_cache_dir=args.grouping_cache_dir,
        lazy_existing_groups=lazy_grouping,
        grouping_model_profile=(
            args.num_local_hub_tokens,
            args.num_global_hub_tokens,
            args.hier_direct_frac,
            args.num_frame_per_block,
        ),
    )


class Distributed:
    """A replica per device. Only the active role's adapter gradients are reduced."""

    def __init__(self):
        self.rank = int(os.getenv("RANK", "0"))
        self.world = int(os.getenv("WORLD_SIZE", "1"))
        self.device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(self.device)
        if self.world > 1:
            dist.init_process_group(
                "nccl", device_id=self.device, timeout=timedelta(minutes=30)
            )

    def gather(self, value):
        if self.world == 1:
            return [value]
        values = [None] * self.world
        dist.all_gather_object(values, value)
        return values

    def checked(self, label, call):
        # SolarWM's collective error pattern. Report a local failure before any
        # rank can enter the next phase's gradient collective.
        result = error = None
        try:
            result = call()
        except Exception as exc:
            if self.world == 1:
                raise
            error = f"{type(exc).__name__}: {exc}"
        if self.world > 1:
            failed = torch.tensor(int(error is not None), device=self.device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item():
                messages = self.gather(error)
                raise RuntimeError(f"{label} failed by rank: {messages}")
        return result

    def primary(self, label, call):
        return self.checked(label, call if self.rank == 0 else lambda: None)

    def choice(self, rng, low, high):
        if low == high:
            return low
        value = torch.empty((), device=self.device, dtype=torch.long)
        if self.rank == 0:
            value.random_(low, high + 1, generator=rng)
        if self.world > 1:
            dist.broadcast(value, src=0)
        return int(value)


class SampleStream:
    """Resume at the consumed cursor even when DataLoader workers have prefetched."""

    def __init__(self, dataset, rank, world, seed, workers, consumed=0):
        self.dataset = dataset
        self.sampler = DistributedSampler(
            dataset, num_replicas=world, rank=rank, seed=seed, drop_last=False
        )
        self.seed, self.workers = seed, workers
        self.consumed = consumed
        self.iterator = None

    def next(self):
        epoch, offset = divmod(self.consumed, len(self.sampler))
        if self.iterator is None or offset == 0:
            self.sampler.set_epoch(epoch)
            indices = list(self.sampler)[offset:]
            # This iterator's worker seed must not consume the training RNG.
            worker_rng = torch.Generator().manual_seed(self.seed + epoch)
            options = {"multiprocessing_context": "spawn"} if self.workers else {}
            loader = DataLoader(
                self.dataset,
                sampler=indices,
                batch_size=None,
                num_workers=self.workers,
                generator=worker_rng,
                **options,
            )
            self.iterator = iter(loader)
        sample = next(self.iterator)
        self.consumed += 1
        return sample

    @property
    def coverage(self):
        return min(len(self.dataset), self.consumed * self.sampler.num_replicas)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def match_id(row, players):
    matches = {
        part
        for player in range(1, players + 1)
        for part in PurePosixPath(row[f"video_path{player}"]).parts
        if part.startswith("match_id=")
    }
    if len(matches) != 1 or any(
        not matches.intersection(PurePosixPath(row[f"video_path{i}"]).parts)
        for i in range(1, players + 1)
    ):
        raise ValueError("All player paths must specify the same match_id")
    return next(iter(matches))


def validation_samples(training, testing, players, count, seed):
    train_matches = {
        match_id(row, players) for row in training.metadata.to_dict("records")
    }
    by_match = defaultdict(list)
    for index, row in enumerate(testing.metadata.to_dict("records")):
        match = match_id(row, players)
        if match not in train_matches:
            by_match[match].append(index)
    if not by_match:
        raise ValueError(
            "No validation matches remain after excluding training matches"
        )
    rng = random.Random(seed)
    for indices in by_match.values():
        rng.shuffle(indices)
    chosen = [
        indices[offset]
        for offset in range(max(map(len, by_match.values())))
        for _, indices in sorted(by_match.items())
        if offset < len(indices)
    ]
    return chosen[:count], sum(map(len, by_match.values()))


def adapter_step(cluster, optimizer, parameters, loss_fn):
    optimizer.zero_grad(set_to_none=True)

    def backward():
        loss = loss_fn()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite loss")
        loss.backward()
        if any(param.grad is None for param in parameters):
            raise RuntimeError("A trainable adapter did not receive a gradient")
        grads = torch.cat([param.grad.reshape(-1) for param in parameters])
        if not torch.isfinite(grads).all().item():
            raise FloatingPointError("Nonfinite adapter gradient")
        return loss.detach(), grads

    loss, grads = cluster.checked("forward/backward", backward)
    if cluster.world > 1:
        dist.all_reduce(grads, op=dist.ReduceOp.SUM)
        grads.div_(cluster.world)
        for param, value in zip(
            parameters, grads.split([p.numel() for p in parameters])
        ):
            param.grad.copy_(value.reshape_as(param.grad))
        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
        loss.div_(cluster.world)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss), float(norm)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def model_args(argv, csv_path):
    from ..inference_args import parse_args

    default = Path(__file__).resolve().parents[2] / "configs/distill.yaml"
    args = parse_args(
        ["--config", str(default), "--metadata_file_name", str(csv_path), *argv]
    )
    if (
        args.num_players != 4
        or args.target_rgb_frames != 165
        or args.num_frame_per_block != 3
        or args.local_attn_size != 21
    ):
        raise ValueError(
            "Expected four players, 165 frames, 3-latent blocks and a 21-latent window"
        )
    if args.num_inference_steps != 4 or args.cfg_scale != 1 or args.grid_fps != 20:
        raise ValueError(
            "The student uses four steps, single-branch conditioning and 20 FPS output"
        )
    return args


def source_digest():
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for p in sorted(root.rglob("*.py")):
        digest.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
    return digest.hexdigest()
