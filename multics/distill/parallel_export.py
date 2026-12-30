"""Single-node cooperative rollout and asynchronous WAN export for test CSV rows."""

import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist

from .player_parallel import PlayerParallel
from .result_video import (
    WanResultWriter,
    decode_reference,
    video_inventory,
)
from .rollout import inference_blocks
from .streaming import LatentScene


@torch.no_grad()
def render(pipe, scene, cp, owners, sigmas, seed):
    rng = torch.Generator(device=pipe.device).manual_seed(seed)
    p, c, t, h, w = scene.latents.shape
    assert (p, c, t, h, w) == (4, 48, 42, 22, 40)

    def noise(count):
        return torch.randn(
            (p, c, count, h, w),
            generator=rng,
            device=pipe.device,
            dtype=pipe.torch_dtype,
        )

    stream = inference_blocks(pipe, scene, sigmas, noise, t, parallel=cp)
    generated = []
    local_z = []

    def track():
        for z in stream:
            if not torch.isfinite(z).all():
                raise FloatingPointError("Nonfinite latent")
            if cp.rank == 0:
                local_z.append(z.cpu())
            yield z

    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    if cp.decode_owner:
        for _, x in cp.decode(pipe.vae, track()):
            if not torch.isfinite(x).all():
                raise FloatingPointError("Nonfinite pixels")
            pixels = ((x.float() + 1) * 127.5).clamp(0, 255).byte()
            generated.append(pixels[0].permute(1, 2, 3, 0).contiguous().cpu())
    else:
        for _ in track():
            pass
    torch.cuda.synchronize()
    elapsed = torch.tensor(
        time.perf_counter() - start, device=pipe.device, dtype=torch.float64
    )
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    if not cp.decode_owner:
        return None
    seconds = elapsed.item()
    started_gt = time.perf_counter()
    gt = decode_reference(pipe.vae, scene.latents[cp.local], pipe.device)
    rgb = torch.cat(generated)
    assert tuple(rgb.shape) == (165, 352, 640, 3) and gt.shape == (165, 1, 352, 640, 3)
    # One copy per player. All four owners see the same ordered player dimension.
    pair = torch.stack((rgb, torch.from_numpy(gt[:, 0]))).to(pipe.device)
    all_views = pair.new_empty((8, *pair.shape[1:]))
    dist.all_gather_into_tensor(all_views, pair, group=owners)
    if cp.rank:
        return None
    frames = all_views.unflatten(0, (4, 2)).permute(1, 2, 0, 3, 4, 5).cpu().numpy()
    ref_time = time.perf_counter() - started_gt
    latents = torch.cat(local_z, dim=2)
    target = scene.latents.cpu()
    assert torch.equal(latents[:, :, :1], target[:, :, :1])
    delta = (latents[:, :, 1:].float() - target[:, :, 1:].float()).square()
    stats = dict(
        phase="evaluation",
        role="student",
        seed=seed,
        players=p,
        latent_height=h,
        latent_width=w,
        latent_frames=t,
        rgb_frames=165,
        attention_backend="sdpa",
        denoise_steps=len(sigmas) - 1,
        world_size=cp.size,
        spatial_shards_per_player=cp.shards,
        rollout_seconds=seconds,
        synchronized_video_fps=165 / seconds,
        reference_and_gather_seconds=ref_time,
        timing_scope="DiT, KV updates, streaming decode, uint8 conversion and local CPU copy; excludes GT, export and encoding",
        latent_mse=delta.mean().item(),
        late_latent_mse=delta[:, :, delta.shape[2] // 2 :].mean().item(),
        output_schema="wan-inference-results/v1",
    )
    return frames, stats


def render_batch(opts, args, pipe, roles, state, testing, cases, identities, cluster):
    from .runtime import write_json

    if (
        cluster.world not in (4, 8)
        or int(os.environ["LOCAL_WORLD_SIZE"]) != cluster.world
        or opts.selection != "csv-first"
        or opts.step < 1
        or state["schema"] != "multics.self_forcing_adapter.v1"
        or args.grid_fps != 20
        or args.seed != 0
    ):
        raise ValueError(
            "Expected one 4/8-GPU node, Self Forcing, csv-first, seed 0 and 20 fps"
        )
    cp = PlayerParallel(dist.group.WORLD, 4)
    owners = (
        dist.group.WORLD
        if cp.shards == 1
        else dist.new_group(ranks=list(range(0, cp.size, cp.shards)))
    )
    roles.select("student")
    pipe.dit.eval()
    pipe.vae.eval()
    folder = opts.run_dir
    results = []
    start = time.monotonic()

    def save(row, frames, record):
        output_index = record["output_index"]
        with WanResultWriter(folder, output_index, frames[1], args.grid_fps) as writer:
            for frame in frames[0]:
                writer.append(frame)
        files = video_inventory(folder, output_index, 4, 165, args.grid_fps)
        assert all(f["size"] == [640, 352] for f in files[:-1])
        record.update(files=files, video=files[-1]["path"])
        write_json(folder / f"video{output_index}_metadata.json", record)
        print(
            "VIDEO_DONE",
            row,
            "seconds",
            round(record["rollout_seconds"], 3),
            "elapsed",
            round(time.monotonic() - start, 2),
            flush=True,
        )
        return record

    pending = None
    with ThreadPoolExecutor(max_workers=1) as encoders:
        for row, index in enumerate(cases):
            if index != row or identities[index]["source_row"] != row:
                raise ValueError(
                    "Cooperative export requires consecutive original CSV rows"
                )
            scene = LatentScene.from_row(testing[index], pipe)
            digest = hashlib.sha256()
            for value in vars(scene).values():
                if value is not None:
                    digest.update(
                        value.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    )
            if len(set(cluster.gather(digest.hexdigest()))) != 1:
                raise ValueError("Inputs differ across ranks")
            if cp.rank == 0:
                print("CP_START", cp.size, row, flush=True)
            result = render(pipe, scene, cp, owners, state["sigmas"], args.seed)
            if cp.rank == 0:
                if pending is not None:
                    results.append(pending.result())
                frames, stats = result
                stats.update(
                    **identities[index],
                    filtered_row=index,
                    row=index,
                    tag=f"student-step{opts.step:06d}",
                )
                pending = encoders.submit(save, row, frames, stats)
                del frames, result
        if pending is not None:
            results.append(pending.result())
    return results
