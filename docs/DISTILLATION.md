# Four-player Self Forcing

Use the environment from the [installation instructions](../README.md#installation) and download the [base bundle](../README.md#model-weights). Run the commands below from the repository root with the project environment active. The shared model preset is [configs/distill.yaml](../configs/distill.yaml). Run `bash scripts/distill.sh init --help`, `bash scripts/distill.sh train --help` or `bash scripts/distill.sh infer --help` for the stage-specific flags.

## Model and inputs

- Supply a complete four-player Multics DiT checkpoint and its matching hparams. The loader builds the model from this checkpoint. Inference also loads `Wan2.2-TI2V-5B/Wan2.2_VAE.pth` below `--wan_model_root` (default `models/Wan-AI`). All distillation stages use cached text embeddings.
- Training takes separate CSV files with at least one validation match absent from the training set. Each row describes one synchronized four-player clip. Use the [precomputed format](../asset/examples/README.md#precomputed-inputs), including `video_path1` through `video_path4` with a common `match_id=...` component, full 42-frame latents, actions, camera poses, prompt embeddings, and a membership file in `group_path`. All referenced files must be readable below the dataset root or by absolute path.
- The bundled four-player examples belong to one match. Use them for ODE initialization or inference. For Self Forcing, prepare a split with multiple matches. A single frame, caption and tick log alone cannot provide the full supervision window.
- Keep the same base checkpoint file for student inference. The student records the SHA-256 digest of its base. A different serialization of the same model has a different digest.

## Initialize the student

Run [causal ODE initialization](../multics/distill/init.py) once on a single GPU before distributed training. The command uses the precomputed four-player examples included in the repository. It requires the base DiT and its configuration. It needs no VAE, text encoder or validation CSV.

```bash
BASE=models/multics/4players
EXAMPLES=asset/examples/4players
NNODES=1 NPROC_PER_NODE=1 bash scripts/distill.sh init \
  --checkpoint "$BASE/checkpoints/model.ckpt" --hparams "$BASE/hparams.yaml" \
  --dataset_path "$EXAMPLES" --train-csv "$EXAMPLES/metadata.csv" \
  --train-cases 1 2 3 4 --seed 0 \
  --warmup-steps 4 --rollout-blocks 3 --ode-substeps 6 \
  --student-lr 0.0001 --run-dir outputs/ode
```

Each of the four updates uses one clip in the order shown. The code draws a target from the first three blocks and a noise level from the four-step schedule. The teacher and student each warm their own anchor cache and condition on the clean prefix. The frozen teacher takes six Euler substeps from that noise level to zero. The student predicts the endpoint in one forward pass. Only the student adapters receive the mean squared error gradient. The fixed anchor is excluded.

The output `outputs/ode/initialized.pt` contains the student and untrained critic adapters, rank, block count, base checkpoint SHA-256 and DMD step zero. `metrics.jsonl` records the loss, gradient norm, case and one-based target block for each ODE update. Use a fresh output directory. You can skip this stage if you already have a compatible step-zero checkpoint with a matching base digest.

For your own initialization clips, change the dataset path and CSV together. `--train-cases` uses `case_id` when present and otherwise uses zero-based filtered row positions. Without this option, the first four available clips are used. Longer runs cycle through the selected clips. The reference initialization used bundled cases 1–4. All five examples come from one match. Treat runs on the bundled examples as demonstrations.

**Independent evaluation.** Choose initialization clips from your training split. In the command above, set `--dataset_path "$DATA" --train-csv "$DATA/train.csv"` and omit `--train-cases` to take the first four clips. Exclude the entire initialization match from validation and testing when using the bundled initialization. The training script checks the Self Forcing split only. Initialization weights contain no dataset identifiers.

## Train

The reference Self Forcing run used **16 workers**, one scene per worker per optimizer update. Run the command below once per node on two nodes with eight GPUs each. Set `MASTER_ADDR` to the reachable address of the first node, `MASTER_PORT` to the same available port on both, and `NODE_RANK` to 0 or 1. Make the same code, base weights, initialization, training data and validation data available on both nodes. Rank zero writes the checkpoints.

```bash
BASE=models/multics/4players
DATA=/path/to/precomputed
NNODES=2 NPROC_PER_NODE=8 NODE_RANK="${NODE_RANK:?}" \
MASTER_ADDR="${MASTER_ADDR:?}" MASTER_PORT="${MASTER_PORT:?}" \
bash scripts/distill.sh train \
  --config configs/distill.yaml \
  --checkpoint "$BASE/checkpoints/model.ckpt" --hparams "$BASE/hparams.yaml" \
  --dataset_path "$DATA" --train-csv "$DATA/train.csv" --val-csv "$DATA/val.csv" \
  --init-student outputs/ode/initialized.pt --seed 0 \
  --student-steps 1000 --critic-steps 3 --student-lr 0.0001 --critic-lr 0.0002 \
  --run-dir outputs/distill
```

For a single-node smoke test, replace the two environment lines with `NNODES=1 NPROC_PER_NODE=1`, use `--student-steps 1` and choose a separate output directory. The global batch size equals the worker count. With 16 workers, 1,000 student updates consume 16,000 scene draws. The four ODE updates are counted separately. Exact results depend on the training split, preprocessing and runtime.

| Setting | Default |
| --- | --- |
| Teacher | Frozen, one conditional prediction |
| Student | Rank 16 on the last four blocks and output head, LR 0.0001 |
| Critic | Rank 16 across all 30 blocks and output head, LR 0.0002 |
| Updates | Three critic updates per student update |
| Window | 42 latent frames, 14 blocks, 21 latent frames of local attention |
| Sampling | BF16, SDPA for streaming, four denoising steps per block |
| Checkpoints | First step, every 20 student steps and the final step |
| Validation | Initial, first, every 50 student steps and final |

The [training loop](../multics/distill/train.py) restores the student and the shared critic projections from the initialization file, expands the critic to all 30 blocks and starts fresh optimizers. Omitting `--init-student` deliberately skips ODE initialization and starts from zero-output adapters. The [rollout](../multics/distill/self_forcing.py) samples a denoising exit, synchronizes it across ranks and retains a gradient for that exit in each block. Earlier KV entries are detached. The [loss](../multics/distill/losses.py) excludes the input anchor and supervises all generated positions. The critic fits the generated samples and the teacher stays frozen.

### Checkpoints and resume

`outputs/distill/checkpoints/step001000/` contains `student.pt`, `training.pt` and `complete.json`. Training also writes `latest.json`, `train_hparams.yaml`, `metrics.jsonl`, `status.json` and TensorBoard events under the run directory.

The launchers write only to local files or a mounted filesystem. Keep training artifacts private. For inference, distribute only `student.pt` and the matching base model information. A separate `initialized.pt` is useful for training.

For a restart, repeat the training command with the same inputs, world size, initialization, code and optimizer settings. Add `--resume outputs/distill/checkpoints/step000020/training.pt` with the latest completed step. The student-step argument is the total target. Only load a trusted training checkpoint because it includes serialized optimizer and random-generator state. The inference adapter alone cannot restore training.

## Generate

Use the [published four-step student](https://huggingface.co/TencentARC/Multics/tree/main/multics/4players/distill/step001000) from the [model bundle](../README.md#model-weights) without running initialization or training. To use your own step 1000 adapter, replace the `--student` path with `outputs/distill/checkpoints/step001000/student.pt`.

```bash
BASE=models/multics/4players
bash scripts/distill.sh infer \
  --checkpoint "$BASE/checkpoints/model.ckpt" --hparams "$BASE/hparams.yaml" \
  --student "$BASE/distill/step001000/student.pt" --step 1000 \
  --dataset_path asset/examples/4players --val-csv asset/examples/4players/metadata.csv \
  --count 1 --run-dir outputs/distill-example
```

Use a fresh output directory. The default selects the literal CSV prefix, without shuffling. For explicitly selected rows, use `--selection csv-rows --source-rows 0 3 --count 2`. Output numbers use the CSV case ID if supplied, otherwise the original zero-based row. The example writes `video1_player01.mp4` through `video1_player04.mp4`, `video1_grid.mp4` and metadata. The grid shows generated views above VAE-decoded references. Inspect `summary.json` and `complete.json` after the run.

The output `metadata.csv` is an index of rendered samples. It contains only `source_row` and `output_index` in selection order. Keep the input CSV separately for reruns. Neither inference path copies training configuration, input paths, captions or match IDs into the result files. The grid includes reference footage and the filenames preserve numeric case IDs. Check that both can be shared before distributing results.

| Launch | Work assignment |
| --- | --- |
| Default | One GPU generates all four views |
| `NPROC_PER_NODE=8` with [`--realtime`](REALTIME.md) | Four GPUs generate the four views and four GPUs decode them concurrently. Add `--benchmark-only` to skip video export. |
| `NPROC_PER_NODE=4` or `8` | Independent CSV rows are divided among GPUs |
| Same settings with `--player-parallel` | All GPUs cooperate on one scene at a time, with one or two shards per player |

The `--player-parallel` export path supports one 4- or 8-GPU node, CSV prefix selection, seed 0, 640 × 352 per view and 165 frames. Explicit case IDs are preserved in the filenames. Floating-point differences can accumulate during autoregressive rollout. The MP4 playback rate of 20 FPS does not measure generation speed.
