# A common augmentation pipeline with alternative State-Verify choices

All configurations follow Figure 5 of the [submitted paper](../papers/SayCan-Plus.pdf) and Section C.1 of the [supplementary material](../papers/520.pdf). **Only State-Verify changes**: Human, Claude Opus 5.5, Kimi-K3 or Gemini-4-Argon. Preparation, screening and candidate evidence are identical before that stage; the processing procedure afterward is the same for every configuration.

## 1. Original evidence and Gemini-4-Argon Reason Filter

1. Start from original Train videos and annotations. Reconstruct the canonical Ready frame, object and box using the trusted-source/geometry selector. Frame SFT uses the corresponding representative. Reconstruct donor candidates per original annotated track; separate tracks retain separate candidate identities.
2. Local Qwen27B generates object names from original images and bbox prompts. Naming batch defaults to four. Group candidates by object name, kitchen/non-kitchen scene and state.
3. **Gemini-4-Argon Reason Filter** checks each donor's object name, annotated state, reason and hop/infeasible type. This preliminary check uses source information; the target-intention judgment occurs at State-Verify. KEEP/CONDITIONAL candidates retain their required context.

Donor representative views use the original full-track quality/anchor selector. Temporal SFT, GRPO and evaluation use their causal pre-query windows.

## 2. Up to eight donors, Gate1, then best two

For each Ready/target-state group, sample up to eight Reason-admitted donors using the recorded seed. **SAM2** extracts their foregrounds. **Gemini-4-Argon Gate1 / Foreground Check** checks actual foreground identity and recognizable subject/state cues. Gemini-4-Argon then ranks passing foregrounds and selects the **best two**, or all if fewer remain. Failed foregrounds are not replenished from another draw.

These same selected donor candidates and foreground evidence enter each State-Verify configuration.

## 3. State-Verify: the configurable judgment

**Human, Claude Opus 5.5, Kimi-K3 and Gemini-4-Argon assess the same candidate evidence under the same target intention and state criterion.** The evidence includes the original extracted foreground and source-state hint. Each configuration records its judgments and retains its own verified donors. Different judgments produce different donor sets for subsequent processing. Invalid or ambiguous model responses do not count as passes.

Human is a State-Verify choice within this complete pipeline. The Human configuration also uses Gemini-4-Argon for Reason Filter, Gate1, best-two selection, placement and final visual review.

## 4. Gemini-4-Argon placement, FLUX editing and visual review

For each configuration's verified donors, **Gemini-4-Argon selects placement positions**, followed by **FLUX.2-dev editing** and **Gemini-4-Argon visual review**. The same procedure preserves foreground scale, the original Ready target and necessary context; rejected edits can trigger position replanning or rejection. The implementation permits up to three distinct positions and records the actual inserted bbox.

State-Verify determines intended availability before insertion. Visual review checks the resulting scene, target preservation, state cues and image integrity after editing. Each accepted image retains the original Ready target and adds an Actionable or Infeasible instance.

The Human/Gemini/Claude/Kimi configurations reported in the supplement yield **351/654/745/964 accepted images**, respectively. The donor decisions and subsequent acceptance determine these counts. **Human351 is the output of the complete Human configuration**, used for the main paper experiment. [All reported results](historical_results.md)

## Execute one configuration or a shared comparison

For a standalone run, select one verifier in `--verifiers` and in `pipeline.json`'s `verifiers` list. Only that verifier and the common Gemini stages need credentials; selecting Human also requires completing its review queue.

For a controlled comparison, select multiple verifiers in one run, for example `--verifiers human gemini claude kimi`. Naming, Reason Filter, sampling, SAM2, Gate1 and best-two selection run once. Every selected verifier receives the same candidate evidence. If multiple verifiers pass the same target/donor case, placement, FLUX editing and visual review run once for that case, and the accepted image is assigned only to the configurations that passed it. This deduplicates identical generation jobs; the resulting sets can overlap. Each configuration keeps its own acceptance manifest and downstream training jobs.

Separate runs remain supported, but matching seeds alone does not establish identical API-generated selections. Before comparing separate executions, verify matching candidate IDs and actual foreground evidence.

The stage records `reason_filter_stage.json`, `donor_samples.json`, `foreground_stage.json`, `donor_selection.json` and `common_prefix.json` provide the inputs for this check. Compare candidate identities and evidence, since run-specific receipt fields can differ. The shared comparison uses one common prefix directly; these checks are especially relevant when comparing separate runs.

For an automatic comparison, select `gemini`, `claude` or `kimi` in the [pipeline configuration](reproduction.md#setup-and-single-pipeline-entry) and execute the pipeline. For the paper protocol, use Gemini-4-Argon as the common model for every configuration; set `common.model` to the ID accepted by your provider. See [API configuration](quickstart.md#configure-paths-and-providers).

For Human State-Verify:

```bash
python tools/run_augmentation.py prepare --dataset /work/intentvideo \
  --config /work/augmentation.json --benchmark-build /work/run/benchmark \
  --output /work/human-run/augmentation --verifiers human
python tools/run_augmentation.py materialize --videos /work/intentvideo --output /work/human-run/augmentation
python tools/run_augmentation.py run --output /work/human-run/augmentation --stage naming --execute --gpu 0
python tools/run_augmentation.py run --output /work/human-run/augmentation --stage common --execute
python tools/run_augmentation.py human-queue --output /work/human-run/augmentation
cp /work/human-run/augmentation/human/response_template.json /work/human-run/augmentation/human/reviews.json
# Complete reviews.json using the supplied queue and foreground evidence.
python tools/run_augmentation.py human-import --output /work/human-run/augmentation
python tools/run_augmentation.py run --output /work/human-run/augmentation --execute --gpu 0
```

The Human queue must be completed before generation proceeds. Each accepted image contributes naming and grounding supervision; the matched temporal adapter initializes from the spatial checkpoint and trains on real video windows while the spatial adapter remains fixed.

## Original SFT label recipe

[build_fresh_augmentation_dataset.py](../tools/build_fresh_augmentation_dataset.py) binds the original canonical frames/boxes to current Qwen nouns, producing two naming/grounding records per original slot. For accepted synthetic scenes, it removes each used original Ready slot's pair once, then contributes four records per scene: preserved Ready naming/grounding and inserted donor naming/grounding. Other base pairs keep their order. Thus:

`records = base_records - 2 × distinct_replaced_Ready_slots + 4 × accepted_scenes`.

Current source identity, noun, intention, canonical Ready frame/box and image bytes must agree; inserted boxes come from the actual accepted scene. This cannot silently copy a Ready bbox onto a different background frame. Accepted counts are measured from the completed run.

For an original-only control, use --original-only --benchmark-build after naming and canonical-frame materialization. It does not require Gemini/Human decisions. Scene-only export is also available without an original base; its labels contain only the four records per scene.

Source, code, configuration, raw-build binding, pixels and stage receipts are checked when continuing a run. Local model fingerprints use configuration hashes and weight-file metadata rather than full tensor-content hashes. See [Reproduction](reproduction.md) and [Models](models.md) for execution and downloads.
