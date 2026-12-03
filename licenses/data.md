# IntentVideo data terms and source attribution

These component-specific terms apply to the dataset at [520zzm/IntentVideo](https://huggingface.co/datasets/520zzm/IntentVideo). The MIT license in the [code repository](https://github.com/Gaoxing-art/SayCan-Plus-Release/blob/main/LICENSE) covers project-authored code only. It does not relicense data, third-party code or model weights.

## IntentVideo annotations and metadata

Copyright © 2026 SayCan+ contributors. The project-authored IntentVideo annotations and metadata are licensed under **[Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/)**. See [annotation license notice](#annotation-license-notice) for the scope and attribution notice, and the [full legal terms](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en).

The grant covers the contributors’ own rights in intention queries, state labels, reasons, bounding boxes, trajectories, annotation-source records and project-authored metadata in `query_index/`, `annotations/`, `data_meta/`, `annotation_provenance/`, `labels.json`, `tasks.json`, `queries.csv`, `videos.csv`, `id_mapping.json` and `paper_examples.json`. Sharing and adaptation are permitted for noncommercial purposes under the license, with attribution, a license link and an indication of modifications.

This grant does not relicense upstream videos, extracted video frames or inherited third-party material. Those materials retain their applicable source terms. The source-video access and redistribution requirements below remain separate from the annotation license.

## Source videos

| Dataset / current path | Clips | Rights holder and source | Applicable upstream terms |
|---|---:|---|---|
| Ego4D / `videos/ego4D/` | 444 | Ego4D consortium and contributing institutions; [official project](https://ego4d-data.org/) | The applicable Ego4D license agreement must be reviewed and accepted through the official access process. No blanket Creative Commons or MIT grant is asserted for these clips. |
| EPIC-KITCHENS / `videos/epic-kitchen/` | 351 | EPIC-KITCHENS dataset creators; [official project and copyright notice](https://epic-kitchens.github.io/2025) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): attribution, a license link, an indication of changes, and noncommercial use. |
| HD-EPIC / `videos/hd-epic/` | 37 | HD-EPIC dataset creators; [official project and copyright notice](https://hd-epic.github.io/site/) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): attribution, a license link, an indication of changes, and noncommercial use. |

IntentVideo selects source clips, uses processed 6-fps video versions, and adds intention queries, object-state labels, reasons and spatial/temporal evidence. `videos.csv` records each distributed clip’s path, size, frame count, frame rate and dimensions; `tasks.json` binds clips to their annotations and split. `id_mapping.json` documents task/query/path identities. These modifications do not imply endorsement by any source dataset creator.

## Identified historical download sources

Maintainer-supplied download links identify the following HF files. Each link’s repository identifier and Xet file identifier matches the corresponding repository metadata and current file-resolution headers. The pinned revisions below identify the versions checked; the expired links do not identify the exact repository commits used at download time.

| Supplied file | Verified HF file page | Mirror terms / evidence scope |
|---|---|---|
| `P01_07.MP4` | [a1raman/epic_kitchens_100 — P01/videos/P01_07.MP4](https://huggingface.co/datasets/a1raman/epic_kitchens_100/blob/a7c3f50f6efbeb8c31ed03f2e699afa93f0615c0/P01/videos/P01_07.MP4) | The mirror declares CC BY-NC 4.0 and attributes EPIC-KITCHENS. IntentVideo task 4 uses a processed clip with this source filename. |
| `P32_06.MP4` | [a1raman/epic_kitchens_100 — P32/videos/P32_06.MP4](https://huggingface.co/datasets/a1raman/epic_kitchens_100/blob/a7c3f50f6efbeb8c31ed03f2e699afa93f0615c0/P32/videos/P32_06.MP4) | The same mirror and terms apply. IntentVideo task 353 uses a processed clip with this source filename. |
| `73352b80-a094-4a98-8e5f-9708c266749e.mp4` | [leduytho/vitra-ego4d-video — named video](https://huggingface.co/datasets/leduytho/vitra-ego4d-video/blob/a5f0a29d3ef856718bb14808e90ec23d9f1ea2a6/73352b80-a094-4a98-8e5f-9708c266749e.mp4) | The checked mirror has no dataset card, license metadata or license file. This example is not among IntentVideo’s 444 released Ego4D clips. |

The maintainer identifies [Gong-Grant/hd-epic-videos-top5](https://huggingface.co/datasets/Gong-Grant/hd-epic-videos-top5) as the HD-EPIC download mirror. At checked revision [`7a2694e61ee3189a5b9cfcd87b121133f6ff0fbe`](https://huggingface.co/datasets/Gong-Grant/hd-epic-videos-top5/tree/7a2694e61ee3189a5b9cfcd87b121133f6ff0fbe), the mirror contains 45 MP4 files. All 37 HD-EPIC clips in IntentVideo have a unique matching source basename after removing the `_6fps_half.mp4` processing suffix. This verifies filename coverage; it does not establish content equivalence after frame-rate conversion and resizing. The checked mirror has no dataset card, license metadata or license file. The [official HD-EPIC copyright notice](https://hd-epic.github.io/site/) specifies CC BY-NC 4.0; retain its attribution and indicate preprocessing changes.

The three identified mirrors and the sample/name matches document the available source evidence. A complete file-by-file record of original downloads and preprocessing remains unverified. Expiring signed URLs and account identifiers are not included here.

The IntentVideo maintainer confirms permission to publicly distribute the 444 processed Ego4D clips in this dataset. This permission covers the maintainer’s distribution of these clips. Users remain responsible for the applicable Ego4D terms and for obtaining any permissions needed for their own redistribution. See the [official Ego4D access process](https://ego4d-data.org/docs/start-here/).

## Attribution

When using source clips, retain the source attribution and applicable license information, and cite the corresponding dataset publications:

- Grauman et al., *Ego4D: Around the World in 3,000 Hours of Egocentric Video*, CVPR 2022. [Official project and citation](https://ego4d-data.org/).
- Damen et al., *Scaling Egocentric Vision: The EPIC-KITCHENS Dataset*, ECCV 2018, and *Rescaling Egocentric Vision: Collection, Pipeline and Challenges for EPIC-KITCHENS-100*, IJCV 2022, as appropriate to the source clips. [Official project and citations](https://epic-kitchens.github.io/2025).
- Perrett et al., *HD-EPIC: A Highly-Detailed Egocentric Video Dataset*, CVPR 2025. [Official project and citation](https://hd-epic.github.io/site/).

For the IntentVideo annotations and task, also cite *SayCan+: Equip Your Buddy Assistant with Human Commonsense and Social Knowledge*. The [code repository](https://github.com/Gaoxing-art/SayCan-Plus-Release) provides the implementation and evaluation protocol. Attribution does not replace any required permission or license acceptance.

## Annotation license notice

```text
IntentVideo annotation license

Copyright (c) 2026 SayCan+ contributors.

The project-authored IntentVideo annotation and metadata contributions are
licensed under the Creative Commons Attribution-NonCommercial 4.0
International License (CC BY-NC 4.0).

License: https://creativecommons.org/licenses/by-nc/4.0/
Full legal terms: https://creativecommons.org/licenses/by-nc/4.0/legalcode.en

Scope

This grant covers the contributors' own rights in intention queries, state
labels, reasons, bounding boxes, trajectories, annotation-source records,
and project-authored benchmark metadata in:

  annotations/
  data_meta/
  annotation_provenance/
  labels.json
  tasks.json
  queries.csv
  query_index/
  videos.csv
  id_mapping.json
  paper_examples.json

Videos, extracted video frames, inherited third-party material, third-party
code and model weights are excluded from this grant and retain their
applicable terms. See the component-specific terms above.
Project-authored code is separately licensed under MIT.

Attribution

Attribute the licensed contributions to "IntentVideo — SayCan+ contributors",
link to the dataset and this license, and identify your modifications.
Use must comply with the full CC BY-NC 4.0 terms, including its noncommercial
condition. No additional license conditions are imposed by this notice.

Dataset: https://huggingface.co/datasets/520zzm/IntentVideo
Code and paper: https://github.com/Gaoxing-art/SayCan-Plus-Release
```
