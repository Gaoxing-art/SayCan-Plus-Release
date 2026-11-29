# Run a completed GRPO model on another machine

A portable inference bundle contains the trained frame adapter, its matched Image-SFT adapter, and a checksum manifest. The receiving machine supplies its own SayCan+ checkout, Qwen3-VL-8B-Thinking backbone and decoded IntentVideo benchmark. It can run inference and scoring without the training machine, vendor tree, optimizer shards or training data.

## Export on the training machine

Run from the release checkout using the Python 3.11 CPU environment. Point `SAYCAN_SOURCE_REPO` to the checkout that actually trained the model. Keep that checkout at its original path with the original code, validated training files, frames and rank shards. This also supports runs made with an earlier checkout that provides the committed-checkpoint verifier.

```bash
export SAYCAN_SOURCE_REPO="$PWD"  # Set the original checkout when exporting an older run.
export SAYCAN_RUN="$SAYCAN_WORK/run"
export SAYCAN_BASE_MODEL="$SAYCAN_WORK/models/Qwen3-VL-8B-Thinking"
export SAYCAN_ARM="$SAYCAN_RUN/gemini"
export SAYCAN_STEP=60
export SAYCAN_IMAGE_ADAPTER="$("$SAYCAN_CPU" tools/latest_checkpoint.py "$SAYCAN_ARM/image_sft/outputs")"

"$SAYCAN_CPU" tools/export_grpo_inference.py export \
  --source-repo "$SAYCAN_SOURCE_REPO" --grpo-job "$SAYCAN_ARM/grpo/job.json" \
  --model "$SAYCAN_BASE_MODEL" --image-adapter "$SAYCAN_IMAGE_ADAPTER" \
  --frame-adapter "$SAYCAN_ARM/grpo/outputs/global_step_${SAYCAN_STEP}/actor/lora_adapter" \
  --output "$SAYCAN_WORK/grpo-inference"
```

Choose a configured committed step, such as `1` for a one-update run. Export checks the frozen training job, parent adapters, frame materialization, code locks and every file in the native checkpoint, including each rank's optimizer, scheduler and RNG data. The bundle contains only `frame/` and `image/` with a PEFT config and safetensors weights each, plus `manifest.json` and `manifest.sha256`. Both PEFT configs use the official base model ID. The manifest records the source config hashes, source job and checkpoint digests, relative bundle filenames and the checksums of the backbone's local inference files at export time. Historical training jobs recorded the backbone config hash only.

Transfer the entire `grpo-inference` directory. Keep the printed `bundle_sha256` with the experiment record. A recipient who gets that digest separately can confirm which bundle the exporter intended.

## Verify and run on the receiving machine

From the receiving checkout, set up the CPU and SFT/inference environments in the [quickstart](quickstart.md). Use local paths here. The example assumes the complete pinned HF benchmark and clips are under `$SAYCAN_WORK/intentvideo`.

```bash
export SAYCAN_BUNDLE="$SAYCAN_WORK/grpo-inference"
export SAYCAN_BASE_MODEL="$SAYCAN_WORK/models/Qwen3-VL-8B-Thinking"
export SAYCAN_EVAL_BUILD="$SAYCAN_WORK/test-benchmark"

"$SAYCAN_CPU" tools/download_models.py --model backbone --destination "$SAYCAN_WORK/models" --execute
"$SAYCAN_CPU" tools/export_grpo_inference.py verify \
  --bundle "$SAYCAN_BUNDLE" --model "$SAYCAN_BASE_MODEL"
"$SAYCAN_CPU" tools/build_benchmark_inputs.py --mode build --splits test \
  --benchmark-root "$SAYCAN_WORK/intentvideo" --videos-root "$SAYCAN_WORK/intentvideo" \
  --output "$SAYCAN_EVAL_BUILD"
"$SAYCAN_CPU" tools/build_benchmark_inputs.py --mode materialize \
  --videos-root "$SAYCAN_WORK/intentvideo" --output "$SAYCAN_EVAL_BUILD"
"$SAYCAN_SFT" tools/infer_dual_adapter.py --model "$SAYCAN_BASE_MODEL" --bundle "$SAYCAN_BUNDLE" \
  --inputs "$SAYCAN_EVAL_BUILD/inference/test_positive.json" --benchmark-build "$SAYCAN_EVAL_BUILD" \
  --gpus 0 --workers-per-gpu 1 --output "$SAYCAN_WORK/transferred-predictions.json"
"$SAYCAN_CPU" tools/evaluate_dual_adapter.py --rows "$SAYCAN_EVAL_BUILD/eval/test.json" \
  --predictions "$SAYCAN_WORK/transferred-predictions.json" --output "$SAYCAN_WORK/transferred-metrics.json"
```

To compare against the exporter’s digest, add `--expected-sha256 "$SAYCAN_EXPECTED_SHA256"` to `verify` after setting the variable from that record. Inference repeats local adapter and backbone checks, verifies its own decoded frames and records the bundle digest in the output lineage. Configure `--gpus` and `--workers-per-gpu` for the receiving hardware. The release default uses eight GPUs and three workers per GPU. To smoke-test a prefix, pass the same `--limit N` to inference and scoring.

Prepared training jobs and materialized benchmark directories bind to their producing checkout and paths. Each destination builds its own benchmark from the pinned raw inputs, using the same split, task selection and frame settings for comparable results. Keep original jobs and rank shards for training audits.
