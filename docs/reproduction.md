# End-to-end reproduction from raw IntentVideo

Use the minimum code/materials here together with the original videos, separately downloaded models, installed environments and your API credentials. See [Models](models.md) and [Data](data.md) first.

## Setup and single pipeline entry

Download the dataset into one root, then extract the two required training vendors:

```bash
python tools/download_dataset.py --destination /work/intentvideo --include-videos
python tools/release_assets.py --group runtime --destination /work/saycan-assets
```

Copy configs/augmentation/fresh.json and configs/pipeline.json to your work area. Configure absolute paths to original videos, 27B naming and 8B backbone models, SAM/FLUX models, local Python environments and provider environment variables. Set pipeline.augmentation_config to your edited augmentation file. The default Human State-Verify route follows the main paper; the other verifier choices are ablations. For a comparison sharing the same prepared evidence, select multiple entries in the same run; identical target/donor generation jobs are deduplicated across configurations. For the paper protocol, keep the common Gemini-4-Argon model fixed while adapting request IDs to your provider. [API configuration](quickstart.md#configure-paths-and-providers) explains route-specific addresses, keys and model names. Only State-Verify varies; the same Reason Filter, up-to-eight donor sampling, Gate1, best-two selection, placement, editing and visual review apply. For the Human queue and candidate-equivalence checks between configurations, see [Augmentation](fresh_augmentation.md).

```bash
python tools/run_pipeline.py --config /work/pipeline.json --output /work/saycan-run
python tools/run_pipeline.py --config /work/pipeline.json --output /work/saycan-run --execute
```

Without --execute this is a plan with zero model/API work. Explicit execution runs the stages in order. Completed stages are recorded with command/output hashes; changes require a new run. Source frames and accepted images are revalidated on resume. CPU preparation writes into a temporary sibling directory and publishes the complete directory atomically. Failed preparations retain a hidden `.failed-*` directory for diagnosis and can be retried. If publication succeeds before the outer journal is saved, the next pipeline execution preserves that unrecorded directory as `.interrupted-*` and rebuilds only that CPU stage. Completed stages and training outputs are retained. This is recovery across completed stages, **not a claimed automatic resume of interrupted GPU training**. A partially failed training or profiling stage stops with its logs; it never silently restarts from author weights or selects old data.

## Reference hardware and final-run settings

The release defaults target **one node with 8 × A100 80GB** for SFT and GRPO. GPU model names are not enforced by code. Model generation, naming and difficulty profiling retain their separate stage settings.

| SFT configuration | Image LR | Frame LR | Effective Image / Frame batch | 8-GPU microbatch | Image / Frame accumulation |
|---|---:|---:|---:|---:|---:|
| Base, Human, Gemini | 2e-4 | 1e-4 | 8 / 8 | 1 | 1 / 1 |
| Claude | 2e-4 | 2e-4 | 8 / 8 | 1 | 1 / 1 |
| Kimi | 2e-4 | 2e-4 | 8 / 8 | 1 | 1 / 1 |

All SFT recipes retain two epochs, language LoRA rank 16 / alpha 32, seed 20261004, cosine scheduling and the original learning rates. `effective_batch = GPUs × microbatch × accumulation`. The registry in `configs/sft/recipes.json` maps each configuration and stage to a shared preset. Only the latest SFT checkpoint is retained; a completed run uses the checkpoint after two epochs.

GRPO defaults to eight GPUs, 60 updates, learning rate 1e-6, eight input windows per update and four rollouts per window (32 responses). The update microbatch is four per GPU; the experience microbatch defaults to two. ReFiD's correction weight remains 0.02, with eight source windows in its normalization. Changing GPU count must preserve these scientific batch definitions.

Full local evaluation reads `configs/inference.json`: eight GPUs and **three independent processes per GPU**, for up to 24 concurrent workers. Each process has its own model and adapter state; it executes frame selection, naming and grounding serially within each record. Predictions are published only after all workers succeed, record IDs cover the full input exactly, and results are restored to input order. An interrupted inference can rerun the identical command: sealed complete shards are verified and reused, while unfinished shards rerun. Keep the `.workers` directory; a changed input, code, checkpoint or worker layout requires a new output path. Concurrent writers to one output are refused. Generation retains greedy decoding, 1,536 maximum new tokens, a 1,024 thinking-token budget, and the existing image-pixel limits. Three workers per GPU matches the final-test configuration inspected on the server.

For a different machine, override SFT hardware in `configs/pipeline.json` and inference devices/concurrency using `--gpus 0,1 --workers-per-gpu 1` or a local copy of `configs/inference.json`. SFT can adapt batch dimensions; the current GRPO interface supports four or eight GPUs. A smaller card may need lower physical concurrency even when the effective batch is unchanged. The small hardware acceptance run below exercises this configuration. CPU tests cover planning, recovery, dispatch and merging.

The pipeline uses the complete benchmark and keeps every query admitted by difficulty screening. Synthetic fixtures under `tests/` check failures and contracts without model costs.

## Small hardware acceptance run

The pinned IntentVideo dataset supplies four Train videos (70, 73, 82, 119), three Test videos (37, 52, 60), their annotations, and eight Image-SFT records referencing three images in `smoke/a100-7/`. The cache includes original training frames and a previously reviewed edit. Its README records the component sources and applicable terms. The recipe uses the Human training configuration and skips all augmentation model/API calls. The official 8B backbone is the only pretrained model needed for this run.

Start in a new work directory, follow the [dataset access instructions](quickstart.md#download-and-verify-the-benchmark-metadata), and set up the CPU, SFT and GRPO interpreters described in the [installation guide](models.md). Set `SAYCAN_WORK`, `SAYCAN_CPU`, `SAYCAN_SFT`, `SAYCAN_GRPO` and `SAYCAN_MODEL` to reader-owned paths. The model directory must contain the pinned Qwen3-VL-8B-Thinking snapshot from [the model list](models.md). With the dependencies installed, run from the repository root:

```bash
"$SAYCAN_CPU" tools/download_dataset.py --destination "$SAYCAN_WORK/intentvideo" --include-smoke-cache
"$SAYCAN_CPU" tools/release_assets.py --group runtime --destination "$SAYCAN_WORK/assets"
export PYTHONPATH="$SAYCAN_WORK/assets/vendor/LLaMA-Factory/src"
export PATH="$(dirname "$SAYCAN_GRPO"):${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
# Tested on a container with 960 GiB of RAM and 10 GiB of shared memory.
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=0.004 RAY_worker_register_timeout_seconds=600

"$SAYCAN_CPU" tools/run_a100_smoke.py \
  --dataset "$SAYCAN_WORK/intentvideo" --assets "$SAYCAN_WORK/assets" \
  --model "$SAYCAN_MODEL" --sft-python "$SAYCAN_SFT" --grpo-python "$SAYCAN_GRPO" \
  --output "$SAYCAN_WORK/smoke" --execute
```

Omit `--execute` for a verified plan. Each invocation checks the dataset checksum manifest, the seven videos and the cached supervision before planning or training. The pipeline regenerates frames and Frame-SFT labels, trains both adapters, profiles the new temporal adapter on one GPU, and selects training windows. It performs one eight-GPU ReFiD-GRPO update with eight distinct windows and four rollouts per window, reloads the checkpoint, then infers and scores all 24 positive Test slots. SFT uses eight GPUs. Inference uses the configured eight GPUs with three workers per card. Preparation and scoring run on CPU. Scores and admissions can vary with the hardware and software stack. The committed checkpoint, predictions and scores are under `$SAYCAN_WORK/smoke/human/`. The stage journal is `$SAYCAN_WORK/smoke/pipeline.json`.

## Equivalent stage commands

These commands show the actual interfaces used by the pipeline. Paths are examples. Choose one verifier and keep the same experiment name through both SFT stages.

### 1. Raw supervision and video frames

```bash
python tools/build_benchmark_inputs.py --mode build \
  --benchmark-root /work/intentvideo \
  --videos-root /work/intentvideo --output /work/run/benchmark
python tools/build_benchmark_inputs.py --mode materialize \
  --videos-root /work/intentvideo --output /work/run/benchmark
```

This reconstructs Uniform32 inputs, all legal FIDs, the original trusted-anchor/geometry Frame-SFT targets and GT-free evaluation inputs. It does not read a previous target CSV.

### 2. Naming and State-Verify augmentation

```bash
python tools/run_augmentation.py prepare --dataset /work/intentvideo \
  --config /work/augmentation.json --benchmark-build /work/run/benchmark \
  --output /work/run/augmentation --verifiers human
python tools/run_augmentation.py materialize --videos /work/intentvideo --output /work/run/augmentation
python tools/run_augmentation.py run --output /work/run/augmentation --stage naming --execute --gpu 0
python tools/run_augmentation.py run --output /work/run/augmentation --stage common --execute --gpu 0
python tools/run_augmentation.py human-queue --output /work/run/augmentation
cp /work/run/augmentation/human/response_template.json /work/run/augmentation/human/reviews.json
# Review each case and complete reviews.json before importing decisions.
python tools/run_augmentation.py human-import --output /work/run/augmentation
python tools/run_augmentation.py run --output /work/run/augmentation --execute --gpu 0
python tools/build_fresh_augmentation_dataset.py --run /work/run/augmentation \
  --verifier human --include-original-base --benchmark-build /work/run/benchmark \
  --output /work/run/human/image_labels.json
```

Qwen generates object names. Gemini-4-Argon performs Reason Filter, Gate1 foreground screening and best-two selection from up to eight donors. The selected State-Verify choice judges these candidates. Its verified donors then undergo Gemini-4-Argon placement, FLUX editing and Gemini-4-Argon visual review. Original labels use the canonical frames/boxes corresponding to Frame SFT2; augmented labels use accepted images and their actual boxes. For an original-only control, use `--original-only --benchmark-build /work/run/benchmark` after naming and frame materialization. See [Augmentation](fresh_augmentation.md) for Human State-Verify and the complete common pipeline.

### 3. Image SFT1, then matched Frame SFT2

```bash
python tools/train_sft.py prepare --stage image \
  --dataset /work/run/human/image_labels.json --model /models/Qwen3-VL-8B-Thinking \
  --recipe human --run-name human --output /work/run/human/image_sft
/envs/sft/bin/python tools/train_sft.py execute --job /work/run/human/image_sft/job.json
SAYCAN_IMAGE_PARENT="$(python tools/latest_checkpoint.py /work/run/human/image_sft/outputs)"
python tools/train_sft.py prepare --stage frame \
  --dataset /work/run/benchmark/frame_sft_train.json --model /models/Qwen3-VL-8B-Thinking \
  --image-parent "$SAYCAN_IMAGE_PARENT" --recipe human --run-name human --output /work/run/human/frame_sft
/envs/sft/bin/python tools/train_sft.py execute --job /work/run/human/frame_sft/job.json
SAYCAN_FRAME_PARENT="$(python tools/latest_checkpoint.py /work/run/human/frame_sft/outputs)"
```

The per-configuration recipes are in configs/sft/recipes.json, which points to shared content-identical presets. Both stages retain two epochs, language LoRA rank16/alpha32, frozen vision/projector, cosine scheduling and SFT seed 20261004. Image LR is 2e-4; Frame LR is 1e-4 for Base/Human/Gemini and 2e-4 for Claude/Kimi. Effective batch is 8 for every SFT configuration. Select --recipe to match the verifier. Hardware defaults use eight GPUs with microbatch one; supplying --world-size 4 automatically derives microbatch/accumulation to preserve their effective batch. Explicitly supplying all hardware settings can change the batch, which is recorded in job.json. Update counts follow the newly generated records, without enforcing historical counts.

Only a completed matched Image-SFT checkpoint can initialize Frame SFT2. Prepared data, images, configuration, source/runtime and parent receipts are checked before execution; loaded SFT2 parent tensors are audited.

### 4. Measure difficulty anew using this Frame SFT2

```bash
python tools/profile_grpo_pool.py prepare --benchmark-build /work/run/benchmark \
  --model /models/Qwen3-VL-8B-Thinking --frame-adapter "$SAYCAN_FRAME_PARENT" \
  --output /work/run/human/profile --seed 20261006
python tools/profile_grpo_pool.py execute --job /work/run/human/profile/profile.json \
  --python /envs/sft/bin/python --gpu 0
python tools/profile_grpo_pool.py finalize --job /work/run/human/profile/profile.json \
  --output /work/run/human/selected
```

This is a dataset-difficulty pre-evaluation, not another SFT update or a separate teacher. The worker freezes the exact new SFT2 adapter, makes one greedy and four sampled predictions, and performs no training. CPU selection recomputes validity/hits from raw responses, retains complete positive queries and writes the selected source rows without modifying their GT. Those five predictions determine the subset only; they are not SFT/GRPO target answers. Formal GRPO generates new rollouts. If no non-extreme query is admitted, the process reports that outcome instead of inventing a pool.

### 5. ReFiD-GRPO

```bash
python tools/train_grpo.py prepare --method ReFiD-GRPO \
  --dataset /work/run/human/selected/train.jsonl --assets /work/saycan-assets \
  --model /models/Qwen3-VL-8B-Thinking --frame-adapter "$SAYCAN_FRAME_PARENT" \
  --image-adapter "$SAYCAN_IMAGE_PARENT" --output /work/run/human/grpo \
  --world-size 8 --max-steps 60
/envs/grpo/bin/python tools/train_grpo.py run --job /work/run/human/grpo/job.json
```

Use --method GRPO for the standard comparison. The GRPO seed remains 20261006, separate from the SFT seed. ReFiD is accepted as a compatibility alias for ReFiD-GRPO. Both initialize actor and frozen reference from this run's Frame SFT2. The matched Image SFT1 head remains frozen. Update microbatch is 4, experience/reference microbatch defaults to 2, and the scientific batch remains eight windows × four rollouts. Training runs save every 30 updates and can stop at 30, 60 or 90. The optional single-update smoke run saves a full checkpoint at step 1. Per-step JSON is telemetry, not a full checkpoint.

The native full checkpoint includes model/optimizer/scheduler/RNG and a COMMITTED receipt. Duplicate execution of the same prepared job is refused before GPU imports. Automatic native checkpoint resume is not exposed by this minimum CLI.

### 6. Dual-adapter inference and evaluation

```bash
/envs/sft/bin/python tools/infer_dual_adapter.py \
  --inputs /work/run/benchmark/inference/test_positive.json --benchmark-build /work/run/benchmark \
  --model /models/Qwen3-VL-8B-Thinking --image-adapter "$SAYCAN_IMAGE_PARENT" \
  --frame-adapter /work/run/human/grpo/outputs/global_step_60/actor/lora_adapter \
  --grpo-job /work/run/human/grpo/job.json --output /work/run/human/predictions.json
python tools/evaluate_dual_adapter.py --rows /work/run/benchmark/eval/test.json \
  --predictions /work/run/human/predictions.json --output /work/run/human/metrics.json
```

Inference verifies the current decoded-frame hashes, GT-free input projection, committed actor and matched Image-SFT lineage before loading the model. The frame adapter selects one supplied frame; the image adapter names and grounds the object in that same frame. Evaluation accepts any legal GT frame/object and retains unreachable positives in the denominator. A frame-SFT-only comparison can use the completed Frame-SFT adapter directly without --grpo-job.

A generic separate API baseline is available through tools/run_api_baseline.py with the rebuilt positive GT-free inputs. It requests all three states and performs no network work unless --execute is supplied.

## CPU validation

Install requirements-cpu.txt and a CPU PyTorch wheel, then:

```bash
python -m unittest discover -s tests -v
python tools/audit_release.py
```

Tests use synthetic annotations/images/adapters and fake external models where needed. The release audit checks source/JSON/links and asset identities. No real generation, GPU training, new Human review or research scores are implied by a CPU pass.

## Distributed materials and source map

GitHub supplies the pipeline, prompts, configs, CPU tests and modified LLaMA-Factory/EasyR1 runtime sources with their licenses. HF supplies annotations, metadata, split definitions, primitive annotation-source evidence and videos under one dataset root. Runtime members have exact hashes in the [asset index](../artifacts/release/index.json).

New executions generate their own object names, masks, judgments, images, supervision and checkpoints. Paper adapters, accepted-image cohorts and completed Human judgments are not bundled. The automatic selector reconstructs each Image- and Frame-SFT target from the current annotations.

| Responsibility | Source |
|---|---|
| Pipeline planning and execution | [run_pipeline.py](../tools/run_pipeline.py) |
| Pinned HF download and verification | [download_dataset.py](../tools/download_dataset.py) |
| Raw annotations, causal windows and supervision | [benchmark.py](../core/data_preparation/benchmark.py) |
| Trusted-source / geometry selector | [geometry_selection.py](../core/data_preparation/geometry_selection.py), [provenance.py](../core/data_preparation/provenance.py) |
| Naming and common augmentation | [naming_worker.py](../core/augmentation/naming_worker.py), [pipeline.py](../core/augmentation/pipeline.py) |
| Donor views, selection and API review | [donor_sources.py](../core/augmentation/donor_sources.py), [donor_selection.py](../core/augmentation/donor_selection.py), [reviewer.py](../core/augmentation/reviewer.py) |
| SAM2 and FLUX generation | [assets.py](../core/augmentation/native/assets.py), [flux_worker.py](../core/augmentation/native/flux_worker.py) |
| Fresh image labels and SFT | [dataset.py](../core/augmentation/dataset.py), [recipes.json](../configs/sft/recipes.json), [train_release.py](../core/training/train_release.py) |
| Fresh difficulty profiling and selection | [profile_worker.py](../core/data_preparation/profile_worker.py), [difficulty.py](../core/data_preparation/difficulty.py) |
| GRPO/ReFiD training and objectives | [train_grpo.py](../tools/train_grpo.py), [trainer.py](../core/grpo/native/trainer.py), [correction_losses.py](../core/grpo/native/correction_losses.py) |
| Dual-adapter inference and validation | [dual_adapter.py](../core/inference/dual_adapter.py), [checkpoints.py](../core/inference/checkpoints.py), [parallel.py](../core/inference/parallel.py) |
| Scoring | [official_evaluator.py](../core/evaluation/official_evaluator.py), [scoring.py](../core/evaluation/scoring.py) |
| Model downloads | [models.json](../configs/models.json), [download_models.py](../tools/download_models.py) |
