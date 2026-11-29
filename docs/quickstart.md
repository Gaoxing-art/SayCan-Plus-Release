# Run IntentVideo and SayCan+

Run commands from the **SayCan-Plus repository root**. Use Python **3.11** for the CPU examples. Python 3.10 cannot run the asset verifier, which uses `hashlib.file_digest`.

The examples store downloaded data and generated outputs outside the checkout. Choose a new output directory when changing an experiment. The [small hardware acceptance run](reproduction.md#small-hardware-acceptance-run) downloads the seven videos and matching image-label cache from HF, then trains and scores without API credentials. Fresh generation also needs working provider endpoints. The current release defaults to 8 × A100 80GB for training and three inference workers per GPU; see the [central parameter table](reproduction.md#reference-hardware-and-final-run-settings).

## 1. Inspect the benchmark on CPU

Download the current code snapshot with a shallow clone. Use an account with access while the repository is private:

```bash
git clone --depth 1 git@github.com:Gaoxing-art/SayCan-Plus.git
cd SayCan-Plus
export SAYCAN_REPO="$PWD"
export SAYCAN_WORK="$HOME/saycan-work"
mkdir -p "$SAYCAN_WORK"
python3.11 -m venv "$SAYCAN_WORK/envs/cpu"
export SAYCAN_CPU="$SAYCAN_WORK/envs/cpu/bin/python"
"$SAYCAN_CPU" -m pip install -r requirements-cpu.txt
```

### Download and verify the benchmark metadata

The dataset has one layout on HF and on disk. Authenticate with your own authorized HF account while it is private:

```bash
export PATH="$SAYCAN_WORK/envs/cpu/bin:$PATH"
hf auth login
"$SAYCAN_CPU" tools/download_dataset.py --destination "$SAYCAN_WORK/intentvideo"
```

This downloads annotations, metadata, indexes and annotation provenance, without videos. The immutable HF revision and checksum manifest hash are pinned in [configs/dataset.json](../configs/dataset.json). Existing correct files are reused; missing files are downloaded. A conflicting existing file is rejected so local edits are preserved. Use a new directory when changing the pinned dataset revision.

```text
$SAYCAN_WORK/intentvideo/
├── annotations/task_<id>.json     # 832 CVAT annotation files
├── data_meta/task_<id>.json       # 832 corresponding metadata files
├── annotation_provenance/        # 416 task-source files and manifest
├── labels.json                   # label and attribute-ID schema
├── tasks.json                    # task IDs and Train/Val/Test split
├── queries.csv
├── videos.csv                    # processed video paths and identities
├── id_mapping.json
├── paper_examples.json
├── checksums.json
└── videos/                       # added with --include-videos
```

GitHub does not duplicate these dataset files. The builder reads `tasks.json` from the supplied benchmark root. Verify an existing metadata download offline with `--verify-only`.

### Reconstruct model inputs and evaluation ground truth

```bash
"$SAYCAN_CPU" tools/build_benchmark_inputs.py \
  --mode build \
  --benchmark-root "$SAYCAN_WORK/intentvideo" \
  --output "$SAYCAN_WORK/inspection"
"$SAYCAN_CPU" tools/build_benchmark_inputs.py \
  --mode verify --output "$SAYCAN_WORK/inspection"
"$SAYCAN_CPU" tools/infer_dual_adapter.py \
  --inputs "$SAYCAN_WORK/inspection/inference/test_positive.json" \
  --check-only
```

`build` writes metadata, manifests and labels. Its status is `PLANNED_NO_PIXELS`: no pixels have been decoded and no model has run. Expected full-split counts are:

| Split | Videos | Queries | Positive query-state slots | Slots with sampled valid evidence |
|---|---:|---:|---:|---:|
| Train | 416 | 1,958 | 2,176 | 2,044 |
| Val | 208 | 918 | 1,023 | 977 |
| Test | 208 | 1,040 | 1,151 | 1,117 |

The same build produces 2,044 frame-SFT records and 1,857 structural GRPO candidates. Actual GRPO training selection happens after difficulty profiling; it is not fixed to these counts. `--check-only` should report `INPUT_CONTRACT_PASS` and 1,151 records.

### Optional CPU tests

Loss and profile-worker tests also require PyTorch. In this CPU environment:

```bash
"$SAYCAN_CPU" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$SAYCAN_CPU" -m unittest discover -s tests -v
```

These tests do not establish GPU training compatibility or reproduce model scores.

## 2. Restore the videos and decode frames

`$SAYCAN_WORK/intentvideo/videos.csv` lists **832 processed 6-fps clips**, totaling **58,433,397,025 bytes** (about **54.42 GiB**). Use the exact processed clips: changing frame rate or timestamps changes the benchmark.

Download videos into the same dataset root:

```bash
"$SAYCAN_CPU" tools/download_dataset.py \
  --destination "$SAYCAN_WORK/intentvideo" --include-videos
```

The downloader verifies every selected file against `checksums.json`. Interrupted downloads can use the same command again. Original video access and use terms remain applicable; see [data license and attribution](../DATA_LICENSE.md).

Set the root **containing** the `videos/` directory:

```bash
export SAYCAN_VIDEOS="$SAYCAN_WORK/intentvideo"
# Example expected file:
# $SAYCAN_VIDEOS/videos/epic-kitchen/P01/P01_02.MP4_6fps_half.mp4
```

After restoring the clips, materialize the metadata build:

```bash
"$SAYCAN_CPU" tools/build_benchmark_inputs.py \
  --mode materialize \
  --videos-root "$SAYCAN_VIDEOS" \
  --output "$SAYCAN_WORK/inspection"
```

This writes decoded frame images and `materialized.json`. The full train/val/test build requests **106,224 distinct frames**; reserve additional disk space beyond the compressed video size. For evaluation only, create a separate build with `--splits test` and materialize that build.

The model input files under `inference/` contain only query, requested state and sampled frames. Ground truth remains under `eval/`. Never send `eval/test.json` to a model as its input.

## 3. Evaluate an API model

This route evaluates a compatible vision-language API without training SayCan+. It needs the decoded frames from Section 2 and your provider's model ID and credentials.

First inspect the request plan:

```bash
"$SAYCAN_CPU" tools/run_api_baseline.py \
  --inputs "$SAYCAN_WORK/inspection/inference/test_positive.json"
```

For the full test split, expect **1,040 queries, 3,120 requests, and 1,151 scored positive slots**. Separate evaluation requests each state independently. This plan makes no API calls.

Configure `SAYCAN_EVAL_BASE`, `SAYCAN_EVAL_MODEL`, and `SAYCAN_EVAL_KEY` in your local shell or credential manager. Use a vision-capable, OpenAI-compatible endpoint that supports the supplied image payload. Then explicitly execute:

```bash
"$SAYCAN_CPU" tools/run_api_baseline.py \
  --inputs "$SAYCAN_WORK/inspection/inference/test_positive.json" \
  --base-url "$SAYCAN_EVAL_BASE" \
  --api-model "$SAYCAN_EVAL_MODEL" \
  --api-key-env SAYCAN_EVAL_KEY \
  --output "$SAYCAN_WORK/api-eval/predictions.json" \
  --execute
"$SAYCAN_CPU" tools/evaluate_dual_adapter.py \
  --rows "$SAYCAN_WORK/inspection/eval/test.json" \
  --predictions "$SAYCAN_WORK/api-eval/predictions.json" \
  --output "$SAYCAN_WORK/api-eval/metrics.json"
```

Execution incurs your provider's API charges. The output also includes `predictions.all_categories.json`. The scoring file contains `metrics` and per-record results. `metrics.Macro_mIoU` is a fraction: multiply by 100 to compare with the paper's percentages.

If a scoring subset lacks a state, its category rates and formal `Macro_mIoU` are `null`; `missing_categories` and `Macro_mIoU_present_categories` identify the limited coverage. Empty scoring inputs are rejected.

The evaluator requires exactly one prediction record for each supplied scoring row, with matching `record_id`. An invalid answer must remain present and receive zero; do not delete failed records. If an API run stops partway, its partial predictions cannot be scored as a complete test run. Automatic API-run resume is not implemented by this entry point.

## 4. Train a new SayCan+ model

Training starts with raw annotations and videos, generates new names and augmented images, trains spatial and temporal adapters, profiles the new temporal model, and runs ReFiD-GRPO. **Choose one State-Verify configuration per output directory.** The paper's Human351 output comes from the complete Human configuration and underlies the 35.61% main result. The default configuration uses Human State-Verify; all configurations follow the [same augmentation pipeline](fresh_augmentation.md).

### Environments and model weights

Keep the GPU environments separate. SFT and GRPO use different PyTorch/Transformers stacks. Install the CUDA-compatible builds for your machine following [Models and environments](models.md); the repository has not established a tested minimum GPU-memory requirement for this regenerated pipeline.

| Environment | Requirements | Role |
|---|---|---|
| CPU | `requirements-cpu.txt` | Orchestration, labels, scoring |
| Naming | `requirements-naming.txt` | Qwen3.5-27B naming |
| SAM | `requirements-generation-sam.txt` | SAM2 foreground extraction |
| FLUX | `requirements-generation-flux.txt` | Image editing |
| SFT | `requirements.txt` + extracted LLaMA-Factory | SFT, profiling, inference |
| GRPO | `requirements-grpo.txt` + extracted EasyR1 | RL training |

Create the GPU environments first (the CPU environment was created in Section 1). **FLUX requires Python 3.12** because its NumPy 2.5.2 dependency excludes Python 3.11:

```bash
for stage in naming sam sft grpo; do
  python3.11 -m venv "$SAYCAN_WORK/envs/$stage"
done
python3.12 -m venv "$SAYCAN_WORK/envs/flux"
```

Install the appropriate CUDA wheels and requirements in each environment following the [installation commands](models.md#install-the-gpu-environments). Extract the supplied runtime sources, then install the training frameworks:

```bash
"$SAYCAN_CPU" tools/release_assets.py --group runtime --destination "$SAYCAN_WORK/assets"
export SAYCAN_SFT="$SAYCAN_WORK/envs/sft/bin/python"
export SAYCAN_GRPO="$SAYCAN_WORK/envs/grpo/bin/python"
"$SAYCAN_SFT" -m pip install -r requirements.txt -e "$SAYCAN_WORK/assets/vendor/LLaMA-Factory"
"$SAYCAN_SFT" -I -c 'from llamafactory.train.tuner import run_exp'
"$SAYCAN_GRPO" -m pip install -r requirements-grpo.txt
"$SAYCAN_GRPO" -m pip install --no-deps -e "$SAYCAN_WORK/assets/vendor/EasyR1"
```

Install the Hugging Face CLI in the environment used for model downloads and authenticate with your own account. Download planning is offline; `--execute` downloads the weights:

```bash
"$SAYCAN_CPU" -m pip install huggingface_hub==2.5.0
export PATH="$SAYCAN_WORK/envs/cpu/bin:$PATH"
hf auth login
"$SAYCAN_CPU" tools/download_models.py --destination "$SAYCAN_WORK/models"
# Run after obtaining any required model access:
"$SAYCAN_CPU" tools/download_models.py --destination "$SAYCAN_WORK/models" --execute
```

The plan prints each exact local directory. Use these directories in the next step. FLUX.2-dev has separate access and license conditions; downloading it does not authorize redistribution of upstream videos.

### Configure paths and providers

```bash
mkdir -p "$SAYCAN_WORK/configs"
cp configs/pipeline.json "$SAYCAN_WORK/configs/pipeline.json"
cp configs/augmentation/fresh.json "$SAYCAN_WORK/configs/augmentation.json"
```

Edit the copied files. JSON paths must be **literal absolute paths**, not strings containing shell variables such as `$SAYCAN_WORK`.

| File | Fields to configure |
|---|---|
| `pipeline.json` | `assets` (runtime sources), `dataset` (the HF download root), `model`, `augmentation_config` |
| `pipeline.json` | `cpu_python`, `sft_python`, `grpo_python`, `inference_python` |
| `pipeline.json` | `verifiers`, `gpu`, SFT hardware fields, `grpo_world_size` |
| `augmentation.json` | `naming.python`, `naming.model_path` |
| `augmentation.json` | `backend.sam2_python`, `backend.sam2_model_path`, `backend.flux_python`, `backend.flux_model_path` |
| `augmentation.json` | `common` and selected `state_verifiers` provider model IDs and environment-variable names |

Set `pipeline.dataset` to your `/absolute/path/to/intentvideo` directory and `pipeline.assets` to the extracted runtime directory. Set `pipeline.augmentation_config` to the copied `augmentation.json`.

Every API route has an editable `model` and names two environment variables. The default shared variables are `SAYCAN_API_BASE` and `SAYCAN_API_KEY`:

```bash
export SAYCAN_API_BASE="https://<your-provider>/v1"
export SAYCAN_API_KEY="<your-own-key>"
```

For example, configure the common route in your local JSON:

```json
{
  "common": {
    "model": "<your-provider-model-id>",
    "base_url_env": "SAYCAN_API_BASE",
    "api_key_env": "SAYCAN_API_KEY"
  }
}
```

The client uses the **OpenAI-compatible `/chat/completions` protocol** with image inputs. An endpoint using a different native protocol needs an adapter. Each `state_verifiers.<name>` route accepts its own model ID and environment-variable names, so providers may be shared or different. Keep keys out of JSON files. If the response reports a different model name, set `returned_model_ids` to the exact allowed response names for that route; unexpected model identities are rejected. Run receipts record requested and returned IDs and generation parameters without storing keys.

The template preserves the paper defaults: Gemini-4-Argon (`gemini-4-argon`) for common stages and Gemini State-Verify, Claude Opus 5.5 (`claude-opus-5-5`) or Kimi K3 (`kimi-k3`) for the respective comparisons. These request strings may be changed to your provider’s names. Replacing the actual model is a different experimental configuration; record its identity and version. For paper comparisons, hold the common model and candidate evidence fixed. Human also requires the common API stages.

Set `verifiers` to a single choice, such as `["gemini"]` or `["human"]`. See [candidate checks](fresh_augmentation.md#execute-one-configuration-or-a-shared-comparison) for comparisons.

SFT and GRPO default to **8 GPUs**. All SFT recipes use microbatch 1, accumulation 1 and 2 epochs; learning rates depend on the stage and verifier. See the [parameter table](reproduction.md#reference-hardware-and-final-run-settings). Select Human only when you intend to provide fresh manual judgments; see [augmentation instructions](fresh_augmentation.md).

### Plan, then execute

```bash
"$SAYCAN_CPU" tools/run_pipeline.py \
  --config "$SAYCAN_WORK/configs/pipeline.json" \
  --output "$SAYCAN_WORK/run" \
  > "$SAYCAN_WORK/configs/pipeline-plan.json"
```

Expected status: `PLAN_ONLY`. Review the printed commands and configured paths. This step does not validate model availability or provider access.

To run generation, API calls and training:

```bash
"$SAYCAN_CPU" tools/run_pipeline.py \
  --config "$SAYCAN_WORK/configs/pipeline.json" \
  --output "$SAYCAN_WORK/run" \
  --execute
```

#### Continue a Human run

For `verifiers: ["human"]`, the pipeline returns `AWAITING_HUMAN_REVIEW` after building the queue. Keep the same run directory and configuration:

```bash
export SAYCAN_RUN="$SAYCAN_WORK/run"  # Same --output path as above.
cp "$SAYCAN_RUN/augmentation/human/response_template.json" \
  "$SAYCAN_RUN/augmentation/human/reviews.json"
# Inspect queue.json and its foreground images; edit reviews.json for every case.
"$SAYCAN_CPU" tools/run_augmentation.py human-import --output "$SAYCAN_RUN/augmentation"
"$SAYCAN_CPU" tools/run_pipeline.py \
  --config "$SAYCAN_WORK/configs/pipeline.json" --output "$SAYCAN_RUN" --execute
```

Each review needs `reviewed: true`, `decision: "PASS"`, `"REJECT"` or `"UNCERTAIN"`, a `reviewer_id` and an `explanation`. Preserve case IDs and hashes. Copy the template only once; retain completed reviews when continuing. [Human review protocol](fresh_augmentation.md#execute-one-configuration-or-a-shared-comparison)

### Outputs

The sequence is raw build → frame decoding → augmentation → Image SFT → matched Frame SFT → difficulty profiling and selection → ReFiD-GRPO → inference → evaluation. Individual commands are documented in [stage-by-stage reproduction](reproduction.md).

For the Gemini configuration, successful completion writes:

```text
run/
├── pipeline.json
├── benchmark/
├── augmentation/
└── human/
    ├── image_labels.json
    ├── image_sft/outputs/
    ├── frame_sft/outputs/
    ├── profile/
    ├── selected/train.jsonl
    ├── grpo/outputs/global_step_60/actor/lora_adapter/
    ├── predictions.json
    └── metrics.json
```

Completed-stage recovery verifies hashes. It does not provide automatic recovery of interrupted GPU training. Changed code or configuration requires a new run directory.

## 5. Run your completed dual-adapter model

Training and in-place inference verify the source run and its receipts. For inference on another machine, export the matched adapters using the [portable inference guide](portable_inference.md). The reader rebuilds benchmark inputs in their own work directory. Paper-trained adapters are not included.

For a completed default Human run, use the following commands. Substitute the chosen verifier for other configurations.

```bash
export SAYCAN_RUN="$SAYCAN_WORK/run"
export SAYCAN_BASE_MODEL="/absolute/path/to/Qwen3-VL-8B-Thinking"
SAYCAN_IMAGE_ADAPTER="$("$SAYCAN_CPU" tools/latest_checkpoint.py "$SAYCAN_RUN/human/image_sft/outputs")"
"$SAYCAN_SFT" tools/infer_dual_adapter.py \
  --inputs "$SAYCAN_RUN/benchmark/inference/test_positive.json" \
  --benchmark-build "$SAYCAN_RUN/benchmark" \
  --model "$SAYCAN_BASE_MODEL" \
  --image-adapter "$SAYCAN_IMAGE_ADAPTER" \
  --frame-adapter "$SAYCAN_RUN/human/grpo/outputs/global_step_60/actor/lora_adapter" \
  --grpo-job "$SAYCAN_RUN/human/grpo/job.json" \
  --output "$SAYCAN_RUN/human/predictions-rerun.json"
"$SAYCAN_CPU" tools/evaluate_dual_adapter.py \
  --rows "$SAYCAN_RUN/benchmark/eval/test.json" \
  --predictions "$SAYCAN_RUN/human/predictions-rerun.json" \
  --output "$SAYCAN_RUN/human/metrics-rerun.json"
```

For a small eight-GPU check, add `--limit 8 --gpus 0,1,2,3,4,5,6,7 --workers-per-gpu 1` to the inference command, and add `--limit 8` to the scoring command. Use fresh output filenames for both. The two commands use the same ordered prefix of the positive export. The input file stays intact for provenance checks and the metrics include the subset size. Omit `--limit` for the full split.

Use the same base-model directory as the completed run. For a new evaluation, use a fresh output filename. If workers fail before the final prediction file is published, repeat the identical command: verified complete shards are reused and incomplete shards rerun. Preserve the adjacent `.workers` directory. Changes to inputs, code, checkpoints or worker layout require a new output filename. Inference selects a frame, predicts the object name, and grounds its box. No annotation answers are passed to the model.

## 6. Common problems

| Symptom | Check |
|---|---|
| `hashlib` has no `file_digest` | Use Python 3.11, not the system Python 3.10 |
| Missing `torch` during CPU tests | Install the CPU PyTorch wheel in the test environment |
| Missing video or frame files | `--mode build` only writes metadata; restore clips and run `materialize` |
| `INPUT_CONTRACT_PASS`, but inference fails later | The contract check does not verify pixels, checkpoints, models or GPU support |
| API model rejected or unavailable | Replace gateway aliases with supported model IDs; verify provider access |
| Checkpoint lineage or job hash failure | Use the matched original run files; do not fabricate receipts or silently bypass verification |
| Prediction count mismatch | Complete all requested rows, preserving invalid answers as zero-score records |
| Final output already exists | Use a new output filename; an interrupted inference without a final output can retry the identical command |
| `Macro_mIoU` is `null` on a small subset | Inspect `missing_categories`; `Macro_mIoU_present_categories` describes represented states only. Use the full Test split for paper comparison |
| Regenerated score differs from the paper | Check the selected State-Verify configuration, accepted-image set, training pool and matched checkpoints against the reported experiment |
