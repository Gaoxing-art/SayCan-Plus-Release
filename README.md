# SayCan+: Equip Your Buddy Assistant with Human Commonsense and Social Knowledge

To ground an intention in video, an assistant must decide which objects are usable and which earlier observations still show their current state. **IntentVideo** benchmarks these decisions in egocentric video. **SayCan+** selects an evidence frame, then names and locates an object in it.

[Paper](papers/SayCan-Plus.pdf) · [Supplement](papers/520.pdf) · [Dataset](https://huggingface.co/datasets/520zzm/IntentVideo) · [Running guide](docs/quickstart.md)

**To train the paper model**, start from the benchmark videos and annotations, run the augmentation APIs, and have a reviewer assess the newly selected candidates at Human State-Verify. The run creates its own accepted images and naming and grounding records. [Train a new SayCan+ model](docs/quickstart.md#4-train-a-new-saycan-model)

**To test the training and evaluation setup**, the optional seven-video run uses a small image-supervision cache and exercises both SFT stages, one ReFiD-GRPO update, inference and scoring on eight A100s. The cache requires an authorized Hugging Face account. [Optional seven-video test](docs/reproduction.md#small-hardware-acceptance-run) · [Private replay cache](https://huggingface.co/datasets/520zzm/IntentVideo/tree/006bdc89de91300fcbdaaa23116c6e977a6ff1ae/smoke/a100-7)

<p align="center">
  <img src="assets/intentvideo_teaser.png" alt="Examples of Ready, Actionable and Infeasible objects in IntentVideo." width="1000">
</p>

## IntentVideo benchmark

The benchmark contains 3,916 intention queries across 832 videos and 99.65 hours. For each query and requested state, a model selects a frame from the supplied history and predicts an object box. A frame is valid when it shows a qualifying object during its latest continuous episode in that state.

| Requested state | What makes an object qualify? |
|---|---|
| Ready | It can fulfill the intention immediately. |
| Actionable | Reasonable preparation would make it usable. |
| Infeasible | Physical or social constraints prevent its intended use. |

The split contains 416 training, 208 validation and 208 test videos. Use the pinned downloader for the videos, annotations and split metadata. [Data layout](docs/data.md) · [Annotation and prediction formats](docs/annotation-format.md) · [Dataset revision](configs/dataset.json)

## Run SayCan+

Follow the running guide to download and verify the benchmark, install the training environments and model weights, and configure the augmentation API credentials. Run the following from the code checkout with those paths configured. Human State-Verify pauses for review. Import the decisions for this run and resume in the same output directory. [Environment and model setup](docs/quickstart.md#environments-and-model-weights) · [API configuration](docs/quickstart.md#configure-paths-and-providers) · [Human review steps](docs/quickstart.md#continue-a-human-run)

```bash
"$SAYCAN_CPU" tools/run_pipeline.py \
  --config "$SAYCAN_WORK/configs/pipeline.json" \
  --output "$SAYCAN_WORK/run" --verifier human --execute
```

The spatial adapter learns naming and grounding on original and augmented images. Its checkpoint initializes the temporal adapter, which learns frame selection on original videos and is refined with ReFiD-GRPO. At inference, the temporal adapter chooses a frame and the spatial adapter grounds the object in it. [Method](docs/method.md) · [Augmentation procedure](docs/fresh_augmentation.md) · [Training parameters](docs/reproduction.md#reference-hardware-and-final-run-settings)

## Evaluate on IntentVideo

The paper evaluates one requested state at a time on 1,151 positive test slots. Macro mIoU gives equal weight to Ready, Actionable and Infeasible. SayCan+ reaches **35.61% macro mIoU**, compared with 31.67% for matched Base SFT. The largest gain is on Actionable objects, from 28.68% to 35.60% state mIoU. [Paper results](docs/historical_results.md)

Use the reconstructed `inference/test_positive.json` as model input and `eval/test.json` as scoring ground truth. [Run an API baseline](docs/quickstart.md#3-evaluate-an-api-model) · [Run a trained SayCan+ model](docs/quickstart.md#5-run-your-completed-dual-adapter-model)

## License

Project code is licensed under MIT. Project-authored IntentVideo annotations and metadata are licensed under CC BY-NC 4.0. Videos and third-party materials retain their source terms. [Code license](LICENSE) · [Annotation license](LICENSE-ANNOTATIONS) · [Data terms and attribution](DATA_LICENSE.md) · [Third-party notices](NOTICE.md)
