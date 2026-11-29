# Standalone zero-shot evaluator

The legacy zero-shot CLI prepares a frame manifest, runs a local or API model and scores its three category slots. For trained SayCan+ adapters use the [dual-adapter inference guide](portable_inference.md).

Run from the release checkout. Point `SAYCAN_DATA` to a verified IntentVideo snapshot with its videos. The published task index supplies relative clip and metadata paths, frame rates and split membership. The query index supplies the exact query IDs within that split.

```bash
export SAYCAN_DATA="$SAYCAN_WORK/intentvideo"
export SAYCAN_ZERO_OUT="$SAYCAN_WORK/zero-shot-test"
"$SAYCAN_CPU" core/evaluation/official_evaluator.py --stage prepare \
  --data-root "$SAYCAN_DATA" --split test --output-dir "$SAYCAN_ZERO_OUT"
```

The release supports `--split train`, `val` and `test`. The default on the published HF layout is Validation (208 videos and 918 queries). Test contains 208 videos and 1,040 queries. If clips are elsewhere, set `--video-root` to the directory containing the indexed `videos/...` paths. Metadata-only preparation can run before downloading clips. Prepare again in a fresh output directory with the clips available so the inference manifest resolves their local paths.

For the local Qwen baseline, set `SAYCAN_ZERO_MODEL` to the local Qwen3-VL-8B-Instruct checkpoint and use the GPU inference environment. Use the same output directory, split and prediction mode across stages.

```bash
"$SAYCAN_SFT" core/evaluation/official_evaluator.py --stage infer \
  --data-root "$SAYCAN_DATA" --split test --output-dir "$SAYCAN_ZERO_OUT" \
  --adapter local-qwen3-vl --model-path "$SAYCAN_ZERO_MODEL"
"$SAYCAN_CPU" core/evaluation/official_evaluator.py --stage evaluate \
  --data-root "$SAYCAN_DATA" --split test --output-dir "$SAYCAN_ZERO_OUT"
```

Use `--split-file "$SPLIT_CSV"` for an existing CSV with `task_id,query_id` columns. On legacy data layouts, the default also recognizes `splits/val_queries.csv`. For a deterministic development prefix, repeat `--limit-queries N` across stages. A metadata download containing only selected tasks can be exercised with a CSV for those task/query pairs. Use `--allow-all` to select every discovered query for development.

API inference accepts `--adapter openai-compatible --api-base-url URL --api-model ID --api-key-env VARIABLE`. Set `--model-name` consistently when scoring a named baseline. The legacy CLI uses the released prompts and scoring functions shared by the wrappers.
