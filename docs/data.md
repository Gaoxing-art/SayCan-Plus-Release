# IntentVideo inputs and regenerated supervision

**Video frame rate: 6 fps.** Use the released processed clips: annotation frame numbers and timestamps refer to these versions. Model inputs sample up to 32 frames from this timeline.

The benchmark's original annotations, schema and official split are scientific inputs. Generated training targets, object names, masks, model decisions and images are outputs. All State-Verify configurations follow the common construction pipeline described in [Augmentation](fresh_augmentation.md).

## Original inputs

Download the [HF dataset](https://huggingface.co/datasets/520zzm/IntentVideo) with [tools/download_dataset.py](../tools/download_dataset.py). Its revision and checksum-manifest hash are pinned in [configs/dataset.json](../configs/dataset.json). The same root contains 832 `annotations/task_<id>.json` files, 832 matching `data_meta/` files, `labels.json`, task/split indexes and `annotation_provenance/` (416 task-source files and a manifest). Annotation provenance supplies original anchors, tracked boxes, source declarations and source-file hashes needed by the selector.

The [HF Dataset Viewer](https://huggingface.co/datasets/520zzm/IntentVideo/viewer/default/train) displays one row per intention query, with train, validation and test tabs. Its three CSV tables under `query_index/` are derived from the original query annotations, scene metadata and video paths. To regenerate them from a full metadata download, run `python tools/export_query_index.py --benchmark-root /work/intentvideo --output /work/query_index`.

`tasks.json` defines 416 Train, 208 Val and 208 Test videos. `queries.csv` supplies task/query/split/scene fields. `videos.csv` describes the 832 processed clips, totaling 58,433,397,025 bytes (54.4203 GiB). These data files are stored only on HF; GitHub contains the parser, reconstruction code, prompts and configuration. See [annotation format](annotation-format.md#ids-paths-and-colors) for IDs and schema.

HF and local relative paths are identical. For example, `videos/ego4D/<name>.mp4` resolves under `/work/intentvideo/`, alongside `annotations/` and `tasks.json`. Add `--include-videos` to download the clips into that same root. File sizes and SHA-256 hashes are verified. The public dataset supports anonymous downloads. See [download instructions](quickstart.md#1-inspect-the-benchmark-on-cpu) and [data terms](../licenses/data.md).

Use `--task-ids` and `--include-videos` to download the original clips and source annotations for a subset. The builder chooses training frames and boxes locally. See the [seven-video example](reproduction.md#small-hardware-acceptance-run).

## Reconstruct frames, targets and GT

```bash
python tools/build_benchmark_inputs.py --mode build \
  --benchmark-root /work/intentvideo \
  --videos-root /work/intentvideo --output /work/saycan-run/benchmark
python tools/build_benchmark_inputs.py --mode materialize \
  --videos-root /work/intentvideo --output /work/saycan-run/benchmark
```

Build is metadata-only. Materialize explicitly decodes original frames through the official extractor. Windows are causal, endpoint-inclusive, at or before the query, with a 135-second lookback and at most 32 uniformly sampled frames. Sampling does not consult GT. Raw dynamic CVAT identities, outside flags, deleted frames and current-state episodes determine valid boxes; visibility gaps do not invent state changes. Boxes are not interpolated.

The build writes:

- frame_sft_train.json: frame-only ShareGPT supervision.
- grpo_train.jsonl: structurally eligible Train candidates, with the complete legal FID set in the coordinator-only answer field.
- eval/{train,val,test}.json: positive slots, retaining positives without sampled evidence.
- inference/{split}_positive.json and _all.json: GT-free worker inputs; _all includes all three requested states for each query.
- Selection proofs, exclusions, frame requests and source/code/output hashes.

Val/Test GT never enters training or model prompts. Evaluation retains unreachable positive slots in its denominator.

## How the SFT representative is chosen

For each Train query and state, the builder selects one frame and its annotated box per track, then ranks those representatives to choose the supervision target. See the [selector](../core/data_preparation/geometry_selection.py) and [annotation-source reconstruction](../core/data_preparation/provenance.py).

The original annotation-source records are matched to current raw GT boxes. Deliberate human/GPT anchors, human changes after SAM, confirmed fully manual tracks and the latest current-track start receive the original provenance priorities. Strict/base geometry tiers additionally consider occlusion, bbox area/aspect typicality, isolated area/aspect/center jumps and image-edge contacts. Suspicious trusted candidates can be replaced by safe geometry from the same track. Tracks without usable trusted evidence take the geometry fallback. Final slot ranking retains the original safety/source/geometry and stable tie-breaking rules.

The same rules apply to every slot. Annotation-origin declarations, including the 37 fully manual track declarations, describe how the benchmark boxes were annotated. The builder decides which sampled frame and box to use. A rebuilt representative can differ from a historical training choice.

The original Image-SFT labels and Frame-SFT target now use the **same newly reconstructed representative frame and box**. Object nouns are bound from this run's Qwen outputs using task/query/category/object identity and matching original-annotation hashes; missing/invalid new nouns are explicit exclusions, never filled from old names. A representative supplies one CE target; every other legal frame remains valid in reward and evaluation. Geometry warnings remain visible and are not described as new visual/human validation.

The full raw CPU rebuild produced 2,044 Frame-SFT examples and 1,857 structural GRPO slots. Whole-query filtering leaves 1,662 queries / 1,823 slots available for new difficulty measurement. These are observations, not hard-coded acceptance counts.

## Fresh GRPO difficulty selection

[profile_grpo_pool.py](../tools/profile_grpo_pool.py) requires this run's completed Frame SFT2 and matching raw-build source hash. This is read-only inference, not another SFT optimization or a supervisory SFT teacher. It executes one greedy plus four sampled frame predictions on eligible **Train** inputs. No GT or selected target appears in those model inputs. The CPU selector independently parses the raw outputs, scores against all legal FIDs, excludes extreme/all-correct/all-wrong queries and balances the admitted queries using the declared scene/category/difficulty policy. Every selected query retains all its positive states. All admitted queries are retained; no fixed query or slot count is imposed.

The five pre-evaluation outputs determine dataset admission only. Formal GRPO generates new rollouts and obtains rewards from Train GT; those old profile responses are not its supervision labels.

New names and actual accepted insertion boxes generate Image-SFT labels. The original base has two naming/grounding records per canonical target with a valid new noun. Each Ready slot used by augmentation loses its original pair once, and each accepted scene contributes four records, following the original paired-label recipe. For the paper's complete Human configuration, 351 accepted images cover 266 original Ready slots: `2,044 - 266 + 2 × 351 = 2,480` slots and `4,960` naming/grounding records. See [the common pipeline](fresh_augmentation.md).
