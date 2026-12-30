"""Single-node, four-player generation with dedicated streaming decoders."""

import hashlib
import math
import time
from statistics import mean

import torch
import torch.distributed as dist

from .player_parallel import PlayerParallel
from .realtime_cache import RealtimeCache
from .result_video import WanResultWriter, decode_reference, video_inventory
from .rollout import inference_blocks
from .runtime import write_json
from .streaming import LatentScene, decode_video_blocks


def scene_timing(records):
    """Each decoder reports cumulative times relative to the start barrier."""
    if len(records) != 8:
        raise ValueError("Expected four producers and four decoders")
    # Seven saturated blocks x four refreshes x 30 transformer layers.
    for rank, record in enumerate(records):
        if record["rank"] != rank or record["graph_replays"] != (
            840 if rank < 4 else 0
        ):
            raise ValueError("Unexpected rank or CUDA graph replay count")
        times = record["done"]
        if len(times) != (0 if rank < 4 else 14) or not all(
            math.isfinite(t) and t > previous
            for previous, t in zip([0.0] + times, times, strict=False)
        ):
            raise ValueError("Invalid decoder timestamps")
    # Use the latest delivery at each boundary, even if the slowest player changes.
    ends = [
        max(values) for values in zip(*(x["done"] for x in records[4:]), strict=True)
    ]
    steady = ends[-1] - ends[7]
    return dict(
        rollout_seconds=ends[-1],
        synchronized_video_fps=165 / ends[-1],
        steady_seconds=steady,
        steady_fps=72 / steady,
        steady_ms_per_block=steady * 1000 / 6,
        first_9_seconds=ends[0],
        peak_gib=max(r["peak_gib"] for r in records),
        ranks=records,
    )


def summarize(samples):
    seconds = sum(x["rollout_seconds"] for x in samples)
    steady = sum(x["steady_seconds"] for x in samples)
    n = len(samples)
    return dict(
        synchronized_video_fps=n * 165 / seconds,
        steady_fps=n * 72 / steady,
        steady_ms_per_block=steady * 1000 / (6 * n),
        seconds_per_scene=seconds / n,
        first_9_seconds=mean(x["first_9_seconds"] for x in samples),
        peak_gib=max(x["peak_gib"] for x in samples),
    )


def digest(tensors):
    result = hashlib.sha256()
    for tensor in tensors:
        result.update(tensor.contiguous().view(torch.uint8).numpy())
    return result.hexdigest()


class FourPlayerPipeline:
    """All ranks participate. Decoder ranks 4..7 yield their corresponding view."""

    def __init__(self, pipe, sigmas, seed):
        self.pipe = pipe
        self.sigmas = sigmas
        self.seed = seed
        self.rank = dist.get_rank()
        if dist.get_world_size() != 8 or len(pipe.dit.blocks) != 30:
            raise ValueError("Expected eight ranks and the 30-layer four-player DiT")
        self.player = self.rank % 4
        dit = dist.new_group(list(range(4)))
        # Every rank must construct NCCL groups in identical order.
        self.link = [dist.new_group([i, 4 + i]) for i in range(4)][self.player]
        self.decoders = dist.new_group(list(range(4, 8)))
        self.parallel = PlayerParallel(dit, 4) if self.rank < 4 else None
        self.cache = RealtimeCache()

    @torch.no_grad()
    def stream(self, scene, chunks=14):
        """Emit CPU (latent, RGB) blocks. Fully drain this iterator on all ranks."""
        pipe = self.pipe
        shape = (1, 48, 3, 22, 40)
        if self.parallel is not None:
            rng = torch.Generator(device=pipe.device).manual_seed(self.seed)

            def noise(count):
                return torch.randn(
                    (4, 48, count, 22, 40),
                    generator=rng,
                    device=pipe.device,
                    dtype=pipe.torch_dtype,
                )

            for block in inference_blocks(
                pipe,
                scene,
                self.sigmas,
                noise,
                3 * chunks,
                parallel=self.parallel,
                realtime=self.cache,
            ):
                torch.cuda.synchronize()
                local = block[self.parallel.local]
                if tuple(local.shape) != shape or local.dtype != pipe.torch_dtype:
                    raise ValueError("Unexpected latent layout")
                dist.send(local.contiguous(), dst=4 + self.player, group=self.link)
                torch.cuda.synchronize()
            return

        def receive():
            for _ in range(chunks):
                z = torch.empty(shape, device=pipe.device, dtype=pipe.torch_dtype)
                dist.recv(z, src=self.player, group=self.link)
                torch.cuda.synchronize()
                yield z

        for i, (z, x) in enumerate(decode_video_blocks(pipe.vae, receive())):
            if x.shape != (1, 3, 9 if i == 0 else 12, 352, 640):
                raise ValueError("Unexpected decoded block")
            if not torch.isfinite(z).all() or not torch.isfinite(x).all():
                raise FloatingPointError("Invalid latent or RGB")
            yield z.cpu(), x.cpu()

    def measure(self, scene, chunks):
        outputs, done = [], []
        previous = self.cache.replays
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for pair in self.stream(scene, chunks):
            outputs.append(pair)
            torch.cuda.synchronize()
            done.append(time.perf_counter() - start)
        torch.cuda.synchronize()
        stats = dict(
            rank=self.rank,
            done=done,
            graph_replays=self.cache.replays - previous,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        if outputs and chunks == 14:
            stats.update(
                player=self.player,
                latent_sha256=digest(z for z, _ in outputs),
                rgb_sha256=digest(x for _, x in outputs),
            )
        return outputs, stats

    def export(self, scene, outputs, folder, index, fps):
        """Collect only after the timed stream has drained."""
        if self.rank < 4:
            return None
        device = self.pipe.device
        gt = decode_reference(
            self.pipe.vae, scene.latents[self.player : self.player + 1], device
        )
        rgb = torch.cat([x for _, x in outputs], dim=2)[0].permute(1, 2, 3, 0)
        pixels = ((rgb.float() + 1) * 127.5).clamp(0, 255).byte()
        pair = torch.stack((pixels, torch.from_numpy(gt[:, 0]))).to(device)
        gathered = pair.new_empty((8, *pair.shape[1:]))
        dist.all_gather_into_tensor(gathered, pair, group=self.decoders)
        if self.rank != 4:
            return None
        frames = gathered.unflatten(0, (4, 2)).permute(1, 2, 0, 3, 4, 5).cpu().numpy()
        with WanResultWriter(folder, index, frames[1], fps) as writer:
            for frame in frames[0]:
                writer.append(frame)
        return video_inventory(folder, index, 4, 165, fps)


@torch.no_grad()
def render_batch(opts, args, pipe, roles, state, testing, cases, identities, cluster):
    roles.select("student")
    pipeline = FourPlayerPipeline(pipe, state["sigmas"], args.seed)
    results = []
    for position, index in enumerate(cases):

        def load_scene(index=index):
            scene = LatentScene.from_row(testing[index], pipe)
            if (
                tuple(scene.latents.shape) != (4, 48, 42, 22, 40)
                or scene.membership is None
                or scene.global_only is None
            ):
                raise ValueError(
                    "Expected 165-frame clips at 640x352 with membership sidecars"
                )
            return scene

        scene = cluster.checked("load real-time inputs", load_scene)
        checksum = digest(x.cpu() for x in vars(scene).values() if x is not None)
        if len(set(cluster.gather(checksum))) != 1:
            raise ValueError("Input data differs across ranks")
        if position == 0:
            # Includes JIT compilation, one saturated block and graph capture.
            # The timed pass starts with a new RNG and empty scene caches.
            pipeline.measure(scene, 8)
        outputs, local = pipeline.measure(scene, 14)
        stats = scene_timing(cluster.gather(local))
        output_id = identities[index]["output_index"]
        stats.update(
            **identities[index],
            row=index,
            rgb_frames=165,
            denoise_steps=4,
            tag=f"student-step{opts.step:06d}",
        )
        if not opts.benchmark_only:
            files = cluster.checked(
                "export four views",
                lambda scene=scene, outputs=outputs, output_id=output_id: (
                    pipeline.export(
                        scene, outputs, opts.run_dir, output_id, args.grid_fps
                    )
                ),
            )
            if cluster.rank == 4:
                stats.update(files=files, video=files[-1]["path"])
        if cluster.rank == 4:
            results.append(stats)
            print(
                f"Row {stats['source_row']}  {stats['synchronized_video_fps']:.3f} FPS  "
                f"steady {stats['steady_fps']:.3f} FPS",
                flush=True,
            )
        cluster.checked(
            "save real-time metrics",
            lambda output_id=output_id, stats=stats: (
                write_json(opts.run_dir / f"video{output_id}_metadata.json", stats)
                if cluster.rank == 4
                else None
            ),
        )
        del outputs, scene
    return results
