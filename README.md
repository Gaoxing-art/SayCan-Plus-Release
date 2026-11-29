# SayCan+

**Equip Your Buddy Assistant with Human Commonsense and Social Knowledge**

[Paper (submission PDF)](papers/SayCan-Plus.pdf) · [Supplement](papers/520.pdf) · [IntentVideo on Hugging Face](https://huggingface.co/datasets/520zzm/IntentVideo) · [Quickstart](docs/quickstart.md)

Given an intention and recent first-person video, which object can the assistant use, and which frame shows it in the relevant state? **IntentVideo** asks this question for three states. **SayCan+** uses a temporal adapter to choose an evidence frame and a spatial adapter to name and locate an object in that frame. [Method](docs/method.md)

![IntentVideo examples showing when an object is Ready, Actionable or Infeasible for a given intention.](assets/intentvideo_teaser.png)

## Choose a starting point

| Goal | What you need | First step |
|---|---|---|
| Inspect annotations and rebuild model inputs | Python 3.11 and benchmark metadata | [CPU quickstart](docs/quickstart.md#1-inspect-the-benchmark-on-cpu) |
| Test training through scoring on seven videos | 8 × A100 80 GB, the pinned 8B backbone and the small image-label cache. No paid API calls. | [Seven-video recipe](docs/reproduction.md#small-hardware-acceptance-run) |
| Train a new model following the paper | Full benchmark, model downloads, augmentation API access, GPUs and a reviewer for Human State-Verify | [Training walkthrough](docs/quickstart.md#4-train-a-new-saycan-model) |
| Run inference and score predictions | A matched pair of trained adapters and reconstructed test inputs | [Inference and scoring](docs/quickstart.md#5-run-your-completed-dual-adapter-model) · [Move a model to another machine](docs/portable_inference.md) |

### First check on CPU

Run this from a shell with Git and Python 3.11. It verifies the bundled runtime sources and documentation links using only the standard library.

```bash
git clone https://github.com/Gaoxing-art/SayCan-Plus-Release.git
cd SayCan-Plus-Release
python3.11 tools/audit_release.py
```

Look for `"status": "PASS"`. To inspect real annotations, install the CPU dependencies and rebuild one training task in a new work directory. This example downloads only metadata and requires no GPU or account.

```bash
work="$(mktemp -d)"
python3.11 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install -r requirements-cpu.txt
"$py" tools/download_dataset.py --task-ids 70 --destination "$work/data"
"$py" tools/build_benchmark_inputs.py --mode build --splits train --task-ids 70 \
  --benchmark-root "$work/data" --output "$work/build"
"$py" tools/build_benchmark_inputs.py --mode verify --output "$work/build"
```

The last command reports `VERIFIED`. For all splits, follow the [CPU quickstart](docs/quickstart.md#download-and-verify-the-benchmark-metadata). The [dataset pin](configs/dataset.json) identifies the exact HF revision and checksum manifest.

## IntentVideo benchmark

**3,916 intention queries · 832 videos · 99.65 hours**. The split contains 416 training, 208 validation and 208 test videos. For each query, the model sees up to 32 frames from the preceding 135 seconds. It must choose a frame within the object's latest continuous episode in the requested state and predict its bounding box. [Data layout](docs/data.md) · [Annotation and prediction formats](docs/annotation-format.md)

| Requested state | When does an object qualify? |
|---|---|
| Ready | It can fulfill the intention immediately. |
| Actionable | Reasonable preparation would make it usable. |
| Infeasible | Physical or social constraints prevent its intended use. |

## What the seven-video run verifies

Four training videos and three test videos exercise both SFT stages, ReFiD-GRPO, dual-adapter inference and scoring. The run reuses eight image-supervision records for three images. It rebuilds frame targets from benchmark annotations. The eight-A100 check decoded 994 frames, generated 41 Frame-SFT records, performed one GRPO update and scored all 24 positive test slots. [Inputs, commands and expected outputs](docs/reproduction.md#small-hardware-acceptance-run)

The full training recipe generates its own object names and edited images. A reviewer supplies fresh decisions at Human State-Verify. The paper-trained adapters and per-slot predictions are outside this release. [Augmentation procedure](docs/fresh_augmentation.md) · [Model revisions](docs/models.md) · [Training settings](docs/reproduction.md#reference-hardware-and-final-run-settings)

## Results reported in the paper

Table 3 evaluates **1,151 positive test query–state slots**. Macro mIoU weights Ready, Actionable and Infeasible equally. Micro mIoU averages over slots. [Paper results and evaluation protocol](docs/historical_results.md)

| Model | Macro mIoU (%) | Micro mIoU (%) |
|---|---:|---:|
| Base SFT | 31.67 | 32.46 |
| SFT + augmentation | 34.87 | 35.29 |
| SayCan+ | **35.61** | **36.19** |

## License and attribution

Project-authored code is licensed under MIT. Project-authored IntentVideo annotations and metadata are licensed under CC BY-NC 4.0. Source videos, model weights and third-party code retain their respective terms. [Code license](LICENSE) · [Annotation license](LICENSE-ANNOTATIONS) · [Video terms and attribution](DATA_LICENSE.md) · [Third-party notices](NOTICE.md)
