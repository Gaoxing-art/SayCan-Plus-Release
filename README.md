<div align="center">

# SayCan+
### Equip Your Buddy Assistant with Human Commonsense and Social Knowledge

[![Code](https://img.shields.io/badge/Code-GitHub-2563EB?logo=github&logoColor=white)](https://github.com/Gaoxing-art/SayCan-Plus-Release)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-IntentVideo-FFD21E)](https://huggingface.co/datasets/520zzm/IntentVideo)

**Zhiming Zhang · Juntao Liang · Wei Chen · Yuhe Tian · Junbin Xiao**

[Overview](#from-object-recognition-to-object-availability) · [Benchmark](#intentvideo) · [Method](#how-saycan-works) · [Results](#results) · [Quickstart](#quickstart) · [Reproduction](#training-and-reproduction)

</div>

## From object recognition to object availability

**“What can I use to fry an egg?”** Recognizing a pan is only the beginning: a clean pan is ready, a dirty one needs washing, and one occupied by another unfinished dish may be unavailable. A useful assistant must connect the intention to **the object's current state, the preparation it needs, and the physical or social constraints on its use**.

![IntentVideo: the same intention can require Ready, Actionable or Infeasible objects, with recent observations supplying the evidence.](assets/intentvideo_teaser.png)

**IntentVideo** turns this question into *state-aware visual intention grounding*: given an intention and recent first-person video, select an evidence frame and locate an object in the requested availability state. **SayCan+** learns both to distinguish these states within a scene and to find observations that still support them.

## IntentVideo

<div align="center">

**832 videos · 3,916 intention queries · 99.65 hours · 6 fps**

</div>

| Requested state | What makes an object qualify? |
|---|---|
| **Ready** | It can fulfill the intention immediately. |
| **Actionable** | Reasonable preparation would make it usable. |
| **Infeasible** | Physical or social constraints prevent its intended use. |

The benchmark combines **444 Ego4D, 351 EPIC-KITCHENS and 37 HD-EPIC clips**, split by video into **416 train / 208 validation / 208 test**. Queries link intentions to object states, reasons, boxes and temporal evidence.

![IntentVideo construction pipeline from first-person videos to intention queries, availability states and verified spatial-temporal annotations.](assets/intentvideo_construction.png)

**Availability changes over time.** A clear earlier view may show the right object in a state that no longer holds. Each query supplies up to 32 frames from the preceding 135 seconds; eligible evidence belongs to the object's **latest continuous episode** in the requested state. Several supplied frames can therefore be valid answers.

> **Use the released 6 fps videos.** Annotation frame numbers and timestamps refer to these processed clips. The model's up-to-32-frame history is sampled from that timeline; 32 is the input length, not a different video frame rate.

[Browse and search the queries](https://huggingface.co/datasets/520zzm/IntentVideo/viewer/default/train) · [Download and data layout](docs/data.md) · [Annotation format](docs/annotation-format.md)

## How SayCan+ works

![SayCan+ method: state-contrastive insertion trains spatial grounding; repair-guided Frame-ID GRPO trains temporal evidence selection; the two adapters combine at inference.](assets/saycan_method.png)

**1. Learn which instance is usable — state-contrastive insertion.** Preserve a real Ready object and insert an Actionable or Infeasible instance of the same category into the scene. Intention-conditioned State-Verify checks the donor; placement, FLUX editing and visual review produce paired supervision. The same intention now points to different instances depending on the requested state. Spatial SFT learns object naming and grounding from original and accepted edited images.

**2. Learn which observation still counts — ReFiD-GRPO.** The temporal policy receives a reward for choosing any state-valid frame. After a well-formed wrong choice, temporarily remove that frame and let the same policy try again. Keep ground-truth-verified corrections, then learn their answer tokens on the **complete original history**. This repair loss supplements GRPO without changing the original rollout rewards or advantages.

At inference, a **temporal adapter selects a frame**, and a **spatial adapter names and localizes the object** in that frame. Both use Qwen3-VL-8B-Thinking with LoRA. The prediction is a frame ID and bounding box. [Method details](docs/method.md) · [Augmentation workflow](docs/fresh_augmentation.md)

## Results

Paper results on **1,151 positive test query–state slots**. Macro mIoU gives the three states equal weight; Micro mIoU averages over slots. Invalid evidence selections score zero.

| Training configuration | Macro mIoU (%) | Micro mIoU (%) |
|---|---:|---:|
| Base SFT | 31.67 | 32.46 |
| SFT + state-contrastive augmentation | 34.87 | 35.29 |
| **SayCan+ (+ ReFiD-GRPO)** | **35.61** | **36.19** |

State-contrastive augmentation improves grounding, and temporal repair further increases the aggregate score. [Full paper results, controls and evaluation protocol](docs/historical_results.md)

## Quickstart

Start with Python 3.11 and Git. This audit verifies bundled runtime sources and documentation links using only the standard library:

```bash
git clone https://github.com/Gaoxing-art/SayCan-Plus-Release.git
cd SayCan-Plus-Release
python3.11 tools/audit_release.py
```

Look for `"status": "PASS"`. Then rebuild one real training task on CPU. The example downloads metadata only and needs no GPU or account:

```bash
work="$(mktemp -d)"
python3.11 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install -r requirements.txt
"$py" tools/download_dataset.py --task-ids 70 --destination "$work/data"
"$py" tools/build_benchmark_inputs.py --mode build --splits train --task-ids 70 \
  --benchmark-root "$work/data" --output "$work/build"
"$py" tools/build_benchmark_inputs.py --mode verify --output "$work/build"
```

The last command reports **`VERIFIED`**. For all splits and optional video downloads, follow the [CPU quickstart](docs/quickstart.md#1-inspect-the-benchmark-on-cpu). Downloads use the exact HF revision and checksum manifest in [configs/dataset.json](configs/dataset.json).

## Training and reproduction

| Goal | Start here |
|---|---|
| Rebuild frames and supervision from public inputs | [Seven-video acceptance run](docs/reproduction.md#small-hardware-acceptance-run) |
| Train spatial and temporal adapters | [Training walkthrough](docs/quickstart.md#4-train-a-new-saycan-model) · [Models and environments](docs/models.md) |
| Run inference and score a completed model | [Inference and scoring](docs/quickstart.md#5-run-your-completed-dual-adapter-model) |
| Move trained adapters to another machine | [Portable inference](docs/portable_inference.md) |

The full recipe builds fresh augmentation with model downloads, API access, GPUs and Human State-Verify decisions. The release contains the code, runtime sources and public benchmark; the paper-trained adapters and per-slot predictions are not distributed. See the [training settings and validation scope](docs/reproduction.md).

`requirements.txt` is the CPU entry point. GPU dependency sets live in `requirements/` because SFT, GRPO, naming, SAM2 and FLUX require different environments. [Installation guide](docs/models.md)

## Citation

```bibtex
@misc{zhang2026saycanplus,
  title  = {SayCan+: Equip Your Buddy Assistant with Human Commonsense and Social Knowledge},
  author = {Zhang, Zhiming and Liang, Juntao and Chen, Wei and Tian, Yuhe and Xiao, Junbin},
  year   = {2026},
  url    = {https://github.com/Gaoxing-art/SayCan-Plus-Release}
}
```

## License

Project-authored code: [MIT](LICENSE). Project-authored IntentVideo annotations and metadata: [CC BY-NC 4.0](licenses/data.md#annotation-license-notice). Source videos, model weights and third-party code retain their respective terms. [Data terms and attribution](licenses/data.md) · [Third-party notices](licenses/third-party.md)
