# Real-time four-player inference

Generate four synchronized views of one world on a single eight-GPU node. GPUs 0–3 each handle one player. GPUs 4–7 each decode one view while the generators work on the next block. The first block contains nine RGB frames per view. The remaining thirteen blocks each contain twelve.

## Run a benchmark

1. Follow [installation and model setup](../README.md#installation). The project pins PyTorch 2.8.0 and Triton 3.4.0. Use eight visible CUDA devices with NCCL peer communication on one node.
2. Use the [step 1000 adapter](https://huggingface.co/TencentARC/Multics/tree/main/multics/4players/distill/step001000) included in the [model bundle](../README.md#model-weights). To benchmark your own [trained student](DISTILLATION.md), set `STUDENT` to its `student.pt` path. The loader verifies the base checkpoint digest recorded by the student.
3. From the repository root, run the following commands in the activated environment. The example reads the five [precomputed four-player clips](../asset/examples/README.md#precomputed-inputs) from this repository. Use an empty output directory on each run.

```bash
BASE=models/multics/4players
STUDENT="$BASE/distill/step001000/student.pt"
DATA=asset/examples/4players

NPROC_PER_NODE=8 bash scripts/distill.sh infer --realtime --benchmark-only \
  --checkpoint "$BASE/checkpoints/model.ckpt" --hparams "$BASE/hparams.yaml" \
  --student "$STUDENT" --dataset_path "$DATA" --val-csv "$DATA/metadata.csv" \
  --count 5 --run-dir outputs/realtime-benchmark

python - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("outputs/realtime-benchmark/complete.json").read_text())
print(report["timing"])
for scene in report["samples"]:
    print(scene["source_row"], scene["synchronized_video_fps"], scene["steady_fps"])
PY
```

To save player MP4s and the comparison grid, omit `--benchmark-only` and use a new directory such as `--run-dir outputs/realtime-videos`. The grid contains the generated views above the decoded references. Each scene finishes timing before reference decoding and encoding start.

The preset uses seed 0, BF16, 640 × 352 pixels per view, 42 latent frames and 165 RGB frames. It expects precomputed actions, camera poses, text embeddings and membership sidecars. The input scene supplies the conditions in advance. This command benchmarks generation from recorded controls. It does not measure live input-to-display latency. For a different CSV, select zero-based rows with `--selection csv-rows --source-rows 0 3 --count 2`.

## How to read the results

In the [reference benchmark](../README.md#reference-results), Multics generated four synchronized views at **approximately 20 FPS on 8 GPUs**. This is the full-clip rate across five evaluation scenes, rounded to the nearest FPS. We used the student after 1,000 updates. The bundled examples and a newly trained adapter can give different results.

One frame advances **all four views**. Each decoder records cumulative completion times after copying both the latent and decoded RGB tensors to host memory. At every block boundary the latest of the four completion times determines when the scene is ready. For a scene, let `t8` and `t14` be the completion times of the eighth and fourteenth blocks.

| Field in `summary.json` under `timing` | Definition for N scenes |
| --- | --- |
| `synchronized_video_fps` | 165 × N divided by the sum of t14 |
| `steady_fps` | 72 × N divided by the sum of (t14 − t8) |
| `steady_ms_per_block` | 12,000 divided by steady FPS |
| `first_9_seconds` | Mean completion time of the first block |
| `seconds_per_scene` | Mean t14 |
| `peak_gib` | Largest PyTorch peak allocated memory on any rank |

The report records the GPU count in `world_size` and omits device names. The top-level `fps` is the MP4 playback setting. The measured rates are in `timing`. At 20 synchronized FPS the steady-state budget is 600 ms per twelve-frame block. Frames arrive in blocks, so the reported rate does not imply a new display update every 50 ms.

- Timing includes sampling, clean KV updates, communication, streaming VAE decoding, finite-value checks and host transfer.
- The first scene warms up eight blocks for compilation and graph capture before its timed pass starts from a fresh cache and seed. Model loading, input preparation, warm-up, hashing, reference decoding, MP4 encoding, network delivery and storage are excluded.
- Per-scene `ranks` entries contain host completion times, output digests on decoder ranks and graph replay counts. The preset checks 840 replays on each generator per scene, from seven saturated blocks × four refreshes × thirty layers.
- For a speed comparison, use the same adapter, CSV rows, GPU topology and timing boundaries. Compare output hashes only for identical inputs and settings. Different kernels and hardware can introduce numerical differences.

## Implementation

[FourPlayerPipeline.stream](../multics/distill/realtime.py) sends each generated latent block to the corresponding decoder over a dedicated process group. Decoder ranks yield CPU tensors as soon as each block is available. All ranks must drain the iterator. Each pipeline instance serves scenes sequentially.

The [sampler](../multics/distill/rollout.py) performs four denoising forwards and one clean KV update per block. It uses a 21-frame latent attention window, with one [visibility plan](../multics/distill/attention_plan.py) per block shared by all layers. The `--realtime` preset enables all four optimizations below.

| Optimization | Implementation |
| --- | --- |
| Action attention | Host-side KV cursors, shared per-block masks and temporal rotary frequencies |
| Player and hub attention | [Triton gather](../multics/distill/gather_kernel.py) reads [packed spans](../multics/distill/packed_gather.py) in key order before SDPA |
| Text conditioning | Reuse per-layer text keys and values within a scene |
| [CUDA graphs](../multics/distill/realtime_cache.py) | Replay text attention, actions and FFN after the window fills. The first forward advances the window eagerly. Player grouping and inter-GPU communication remain dynamic. |

For fewer GPUs, see the [standard student inference options](DISTILLATION.md#generate). The `--player-parallel` path uses spatial sharding on eight GPUs and is mutually exclusive with `--realtime`.
