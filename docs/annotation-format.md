# IntentVideo annotation and prediction formats

The HF dataset provides raw CVAT JSON, not one flat JSON record per question. All paths below are relative to the HF dataset root and are preserved by the downloader. Keep the label schema, task metadata and split index with the annotations.

## Files and interpretation

| File | Meaning |
|---|---|
| `annotations/task_<id>.json` | Queries in `tags`; object trajectories in `tracks` and their `shapes` |
| `data_meta/task_<id>.json` | Frame dimensions/range, deleted frames and other CVAT metadata |
| `labels.json` | Maps `label_id` and attribute `spec_id` to names |
| `tasks.json` | Stable task IDs, annotation/video references and Train/Val/Test split |
| `videos.csv` | Expected processed clip path, size, fps, dimensions and split |
| `annotation_provenance/` | Original training annotation anchors and trajectories needed by the representative selector |

Do not infer attribute meanings from a number alone. In the current schema, `object_actionable`, `object_infeasible`, `object_ready` and `query` have separate IDs. `query_id` and `object_id` link a trajectory to its query-conditioned object. Reasons are provided where applicable.

Raw rectangle `points` are pixel coordinates `[x_min, y_min, x_max, y_max]` in the annotated processed frame. The decoder and evaluator use the corresponding metadata dimensions. These are different from the **0–1000 normalized coordinates** in model predictions.

Query tags store a frame index; the evaluator derives seconds from the frame offset and fps. Do not treat raw CVAT frame indices as model frame IDs. `outside`, occlusion, deleted frames and current-state evidence determine validity; copying or interpolating boxes across absent annotations can change scoring. Use the released builder as the authoritative parser.

## IDs, paths and colors

Tasks are numbered `1`–`832`; annotation and metadata filenames use zero padding (`task_0001.json`–`task_0832.json`) so filename order is numeric. Each video's query IDs are `1`–`N` in ascending query-frame order. Queries on the same frame keep their original relative order. All three object classes use the same remapped query IDs.

`annotations/` contains query text, object states, reasons, boxes and tracks. `data_meta/` contains video dimensions, frame ranges and decoding metadata; it is a separate, required input. Both files are bound to a video by [tasks.json](https://huggingface.co/datasets/520zzm/IntentVideo/blob/main/tasks.json). Ego4D videos are directly under `videos/ego4D/`, with their original MP4 basenames.

The [ID mapping](https://huggingface.co/datasets/520zzm/IntentVideo/blob/main/id_mapping.json) connects old task/query/path identities and records object-ID changes within individual queries. Historical annotation-source records use `retired:<old-query-id>` for queries absent from the final benchmark, preventing collisions with current IDs; original source-file paths and hashes remain intact.

| State | Label color from main-paper Fig. 1 |
|---|---|
| Ready | `#72DA00` |
| Actionable | `#237BD0` |
| Infeasible | `#E8B53F` |

Ready has an optional `reason` attribute (`spec_id: 37`) for the explanation shown in the teaser. [Paper examples](https://huggingface.co/datasets/520zzm/IntentVideo/blob/main/paper_examples.json) identifies the checked query/object pairs and their canonical text. Main-paper wording takes precedence for repeated supplement examples; synthetic insertions remain separate from original video annotations.

## Released model input

The builder exports `inference/<split>_positive.json` and `<split>_all.json`. Each row has:

- `record_id`, `task_id`, `query_id`, `target_category`;
- `query`: IDs, intention text and `query_timestamp` in seconds;
- `manifest.frames`: `sample_id`, original frame index, timestamp, local image path, width and height.

The sample IDs are strings such as `F000`, assigned within the supplied window. Each window uses up to 32 endpoint-inclusive uniformly sampled frames from the preceding 135 seconds. Only observations at or before the query are supplied.

The exported input omits ground-truth boxes, object names, annotation provenance and chosen training targets. Keep the scoring rows in `eval/<split>.json` separate.

## Separate prediction

The final prediction JSON is either:

```json
{"prediction": null}
```

or, for example:

```json
{"prediction": {"frame_id": "F003", "bbox": [100, 200, 400, 600]}}
```

This example illustrates syntax only. The frame ID must actually exist in the input; box coordinates are normalized to `[0,1000]`, with positive width and height. The model returns at most one instance for the requested state.

`tools/evaluate_dual_adapter.py` reads a JSON array of records containing at least:

```json
{
  "record_id": "T0022_Q1_READY",
  "first_output": "{\"frame_id\": \"F003\"}",
  "raw_output": "{\"prediction\": {\"frame_id\": \"F003\", \"bbox\": [100, 200, 400, 600]}}"
}
```

`first_output` is the temporal selection response used for FrameHit; `raw_output` is the end-to-end prediction used for spatial matching. Both are strings. Preserve the actual model outputs and stable record IDs; do not fill failed answers with ground truth.

## Evaluation conventions

- Main Separate evaluation contains **1,151 positive Test slots**: 667 Ready, 296 Actionable and 188 Infeasible.
- A prediction can match any acceptable object box in its selected valid frame. The representative selected for SFT is not the only correct evaluation target.
- Invalid outputs and the **34 slots without sampled valid evidence** remain in the denominator with zero credit.
- Macro mIoU averages the three state mIoUs equally; micro mIoU averages all positive slots. If a subset lacks a state, formal Macro mIoU is `null`; `Macro_mIoU_present_categories` is a subset diagnostic, not the paper metric.
- `metrics.Macro_mIoU`, IoU and recall outputs are fractions. Multiply by 100 when reporting percentages.
- A hidden-test leaderboard would be a separate release policy. The HF dataset includes Test ground truth in its annotations; GitHub supplies the builder.

See [the original data guide](data.md) and [official evaluator](../core/evaluation/official_evaluator.py) for parsing and matching rules.
