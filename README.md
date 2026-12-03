<div align="center">

# SayCan+
**Equip Your Buddy Assistant with Human Commonsense and Social Knowledge**

[![Code](https://img.shields.io/badge/Code-GitHub-2563EB?logo=github&logoColor=white)](https://github.com/Gaoxing-art/SayCan-Plus-Release)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-IntentVideo-FFD21E)](https://huggingface.co/datasets/520zzm/IntentVideo)

[IntentVideo](#intentvideo) · [SayCan+](#how-saycan-works) · [Results](#results) · [Quickstart](#quickstart) · [Reproduction](#training-and-reproduction)

</div>

![A clean pan, a pan that needs washing, and a pan already in use illustrate the three availability states in IntentVideo.](assets/intentvideo_teaser.png)

## From object recognition to object availability

**“What can I use to fry an egg?”** A clean pan is ready to use. A pan in the sink may need washing. Using a pan that is already cooking another dish would interrupt the meal in progress. All three are pans, but the answer depends on what is happening when the question is asked.

**IntentVideo** brings this distinction into first-person video. Given a request, a model finds an observation that still reflects the object's state and draws a box around the relevant instance. **SayCan+** learns to make these choices from examples of how the same kind of object can be ready, require preparation, or be unavailable.

## IntentVideo

**832 videos · 3,916 human-written queries · 99.65 hours · 6 everyday settings**

| State | When does an object qualify? |
|---|---|
| **Ready** | The person can use it immediately. |
| **Actionable** | A reasonable preparation step, or a sequence of steps, makes it usable. |
| **Infeasible** | A physical or social constraint prevents its use for this request. |

In the outdoor example below, a helper needs to clear a second walkway while the wearer works in the garden. The leaf blower would do the job, but the wearer is already using it. The hand on the blower helps explain why the helper needs another tool.

[![Six annotated episodes from Home, Kitchen, Other, Outdoor, Other Indoor, and Factory & Workshop. Each pairs a request with frames, object boxes, and an explanation.](assets/intentvideo_examples.png)](assets/intentvideo_examples.png)

**Which observations count?** An object can leave the camera's view and still be available. An earlier box counts if it falls within the object's latest continuous episode in the requested state. A view from before an intervening state change can show the right object and still be out of date.

Annotators write the requests, assign states and record the relevant preparation or constraint. They review and correct the boxes propagated by the tracker. The videos come from Ego4D (444), EPIC-KITCHENS (351), and HD-EPIC (37). The train, validation, and test splits contain 416, 208, and 208 videos, respectively.

The released videos run at **6 fps**. Frame IDs and timestamps refer to these clips. For evaluation, each query uses up to 32 frames sampled from the preceding 135 seconds.

[Browse the queries](https://huggingface.co/datasets/520zzm/IntentVideo/viewer/default/train) · [Download the data](docs/data.md) · [Read the annotation format](docs/annotation-format.md)

## How SayCan+ works

**Learning availability.** State-contrastive insertion preserves a Ready object in a real training image and adds an Actionable or Infeasible instance of the same category. During **State-Verify**, a verifier checks whether the proposed instance fits the request and the intended state. After editing and visual review, the image supplies two grounding examples. The scene and request stay the same, but changing the requested state changes which object the model should locate.

**Learning to select evidence.** ReFiD-GRPO rewards the temporal adapter for selecting any frame with valid evidence. After an incorrect frame choice, the policy tries again with that frame removed. A verified correction becomes a training target on the full history, where the original distractor is visible again.

![SayCan+ training and inference, including state-contrastive insertion, temporal policy repair, and the spatial grounder.](assets/saycan_method.png)

At inference, the temporal adapter selects a frame and the spatial adapter names and localizes an object in it. Both adapters use Qwen3-VL-8B-Thinking with LoRA. [Method details](docs/method.md) · [Augmentation workflow](docs/fresh_augmentation.md)

## Results

**Human State-Verify during training.** The two augmented configurations below use images from the pipeline in which human annotators verified each proposed availability state against the request. Base SFT uses the original training data. The table reports **model grounding scores** on the IntentVideo test set under *Separate* evaluation, where each prediction is requested for one state at a time.

| Training configuration | Macro mIoU (%) | Micro mIoU (%) |
|---|---:|---:|
| Base SFT | 31.67 | 32.46 |
| SFT + state-contrastive augmentation | 34.87 | 35.29 |
| **SayCan+** (augmentation + ReFiD-GRPO) | **35.61** | **36.19** |

Scores cover all 1,151 positive query–state pairs from 1,040 test queries. Macro mIoU weights the three states equally. Micro mIoU weights each pair equally. With frame predictions held fixed, augmentation alone improves macro mIoU by 2.36 points on the Base SFT frames. [Full results, including model-based State-Verify and ablations](docs/historical_results.md)

## Quickstart

With Git and Python 3.11 installed, clone the repository and check that the release files are intact.

```bash
git clone https://github.com/Gaoxing-art/SayCan-Plus-Release.git
cd SayCan-Plus-Release
python3.11 tools/audit_release.py
```

Once the check reports `"status": "PASS"`, you can rebuild one training task on CPU using only its metadata.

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

The last command reports **`VERIFIED`**. For all splits and optional video downloads, follow the [CPU quickstart](docs/quickstart.md#1-inspect-the-benchmark-on-cpu). Downloads use the dataset revision and checksums in [configs/dataset.json](configs/dataset.json).

## Training and reproduction

| Goal | Start here |
|---|---|
| Rebuild frames and supervision from public inputs | [Seven-video acceptance run](docs/reproduction.md#small-hardware-acceptance-run) |
| Train spatial and temporal adapters | [Training walkthrough](docs/quickstart.md#4-train-a-new-saycan-model) · [Models and environments](docs/models.md) |
| Run inference and score a completed model | [Inference and scoring](docs/quickstart.md#5-run-your-completed-dual-adapter-model) |
| Move trained adapters to another machine | [Portable inference](docs/portable_inference.md) |

The release includes the benchmark, training and evaluation code, and runtime sources. Reproducing the full training run requires model downloads, API access, GPUs, and human verification for the configuration reported above. Paper-trained adapters and per-slot predictions are not included. [Training settings and validation scope](docs/reproduction.md)

For CPU work, install `requirements.txt`. The GPU stages have separate environments. [Installation guide](docs/models.md)

## Citation

[BibTeX citation for SayCan+](docs/citation.bib)

## License

Project-authored code: [MIT](LICENSE). Project-authored IntentVideo annotations and metadata: [CC BY-NC 4.0](licenses/data.md#annotation-license-notice). Source videos, model weights and third-party code retain their respective terms. [Data terms and attribution](licenses/data.md) · [Third-party notices](licenses/third-party.md)
