"""Decode a rollout and measure the synchronized four-player timeline."""

import json
import math
import os
import time
from dataclasses import replace

import torch

from .streaming import rollout_blocks


def extend_controls(scene, frames):
    """Repeat only controls for a labeled stress test. No later reference video is added."""

    def repeat(value, axis, length):
        if value is None:
            return None
        copies = (length + value.shape[axis] - 1) // value.shape[axis]
        return torch.cat([value] * copies, dim=axis).narrow(axis, 0, length)

    # Full clips are 4*T-4 actions after dropping the terminator. Pad their final
    # latent's missing action ticks so a repeat does not shift the next period.
    missing = 4 * len(scene.labels) - scene.keyboard.shape[1]
    keyboard = torch.nn.functional.pad(scene.keyboard, (0, 0, 0, missing))
    mouse = torch.nn.functional.pad(scene.mouse, (0, 0, 0, missing))
    return replace(
        scene,
        keyboard=repeat(keyboard, 1, frames * 4),
        mouse=repeat(mouse, 1, frames * 4),
        camera=repeat(scene.camera, 1, frames),
        labels=repeat(scene.labels, 0, frames),
        active=repeat(scene.active, 0, frames),
        membership=repeat(scene.membership, 0, frames),
        global_only=repeat(scene.global_only, 0, frames),
    )


def write_event(folder, event):
    line = json.dumps(event, allow_nan=False)
    print(line, flush=True)
    with (folder / "metrics.jsonl").open("a") as file:
        file.write(line + "\n")


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def save(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def evaluate(
    pipe,
    roles,
    scene,
    sigmas,
    blocks,
    seed,
    folder,
    tag,
    *,
    role,
    fps,
    decode=False,
    stress=False,
    renoise=True,
    save_latents=True,
    output_index=None,
    rollout_fn=None,
):
    roles.select(role)
    rng = torch.Generator(device=pipe.device).manual_seed(seed)
    p, c, _, h, w = scene.latents.shape

    def noise(count):
        return torch.randn(
            (p, c, count, h, w),
            generator=rng,
            device=pipe.device,
            dtype=pipe.torch_dtype,
        )

    end = blocks * pipe.num_frame_per_block
    if stress:
        scene = extend_controls(scene, end)
    iterator = (rollout_fn or rollout_blocks)(
        pipe, scene, sigmas, noise, end, renoise=renoise
    )
    if decode:
        from .streaming import decode_video_blocks

        iterator = decode_video_blocks(pipe.vae, iterator)
    writer = None
    reference_seconds = None
    if decode:
        import imageio.v2 as imageio

        if output_index is not None:
            from .result_video import WanResultWriter, decode_reference

            if stress or scene.latents.shape[2] < end:
                raise ValueError("WAN comparison grid requires the complete GT clip")
            before_reference = time.perf_counter()
            reference = decode_reference(
                pipe.vae, scene.latents[:, :, :end], pipe.device
            )
            reference_seconds = time.perf_counter() - before_reference
            writer = WanResultWriter(folder, output_index, reference, fps)
        else:
            writer = imageio.get_writer(
                folder / f"{tag}.mp4", fps=fps, quality=8, macro_block_size=None
            )
    latents, times = [], []
    cuda = torch.device(pipe.device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(pipe.device)
    synchronize(pipe.device)
    started = time.perf_counter()
    try:
        for result in iterator:
            if writer is None:
                current = result
            else:
                current, pixels = result
                for frame in pixels.unbind(2):
                    if output_index is not None:
                        players = ((frame.float() + 1) * 127.5).clamp(0, 255).byte()
                        writer.append(players.permute(0, 2, 3, 1).cpu().numpy())
                    else:
                        grid = torch.cat(tuple(frame), dim=-1).permute(1, 2, 0)
                        grid = (
                            ((grid.float() + 1) * 127.5)
                            .clamp(0, 255)
                            .byte()
                            .cpu()
                            .numpy()
                        )
                        writer.append_data(grid)
            if not torch.isfinite(current).all():
                raise FloatingPointError(f"{tag} produced nonfinite latents")
            latents.append(current.cpu())
            synchronize(pipe.device)
            times.append(time.perf_counter() - started)
    finally:
        if writer is not None:
            writer.close()
    if output_index is not None and decode and writer.position != len(reference):
        raise RuntimeError("Incomplete generated/GT comparison video")
    if output_index is not None and decode:
        # Include all five encoders' final flush in standardized-output throughput.
        times[-1] = time.perf_counter() - started
    generated = torch.cat(latents, dim=2)
    if not torch.equal(generated[:, :, :1], scene.latents[:, :, :1].cpu()):
        raise RuntimeError("First latent changed during streaming inference")
    if save_latents:
        save(folder / f"{tag}.pt", generated)
    per_block = [times[0]] + [right - left for left, right in zip(times, times[1:])]
    result = {
        "phase": "evaluation",
        "tag": tag,
        "role": role,
        "seed": seed,
        "players": p,
        "latent_height": h,
        "latent_width": w,
        "denoise_steps": len(sigmas) - 1,
        "latent_frames": end,
        "rgb_frames": 1 + 4 * (end - 1),
        "rollout_seconds": times[-1],
        "first_block_seconds": per_block[0],
        "block_p95_seconds": sorted(per_block)[math.ceil(0.95 * len(per_block)) - 1],
        "decode_and_video_write": decode,
        "repeated_controls": stress,
        "attention_backend": os.environ.get("WAN_HIER_INFER_KERNEL", "sdpa"),
        "peak_gpu_gib": torch.cuda.max_memory_allocated(pipe.device) / 2**30
        if cuda
        else None,
    }
    result["synchronized_video_fps"] = result["rgb_frames"] / result["rollout_seconds"]
    if reference_seconds is not None:
        result.update(
            output_schema="wan-inference-results/v1",
            output_index=output_index,
            reference_decode_seconds=reference_seconds,
            timing_scope="generation, generated VAE decode and five video writes; GT decode excluded",
        )
    if len(times) > 1:
        steady_frames = 4 * (end - pipe.num_frame_per_block)
        result["steady_synchronized_video_fps"] = steady_frames / (times[-1] - times[0])
    if not stress and scene.latents.shape[2] >= end:
        error = (
            generated[:, :, 1:].float() - scene.latents[:, :, 1:end].cpu().float()
        ).square()
        midpoint = error.shape[2] // 2
        result["latent_mse"] = float(error.mean())
        result["late_latent_mse"] = float(error[:, :, midpoint:].mean())
    write_event(folder, result)
    return result
