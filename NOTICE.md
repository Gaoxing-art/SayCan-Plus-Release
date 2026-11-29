# Source and model notices

Project-authored SayCan+ code is licensed under the [MIT License](LICENSE), copyright (c) 2026 SayCan+ contributors. Project-authored benchmark annotations and metadata are separately licensed under [CC BY-NC 4.0](LICENSE-ANNOTATIONS). Upstream videos and inherited third-party materials retain their source terms, as specified in [DATA_LICENSE.md](DATA_LICENSE.md). Third-party source and model weights retain their original terms.

The runtime asset pack retains source and original license files for:

- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), including the collected modifications required by the native SFT worker.
- [EasyR1](https://github.com/hiyouga/EasyR1), including the collected backend modifications required by GRPO.
- Native ReFiD/FSDP/LoRA integration and memory patches retain their source provenance beside the code.

Exact runtime pack members are inventoried by SHA256. Credentials, old environment files, experimental launchers and image/model caches are excluded.

Qwen, SAM2 and FLUX.2-dev remain separately downloaded models with their own terms. FLUX.2-dev access/license conditions must be accepted by the reader; see [Models](docs/models.md). Original Ego4D/EPIC/HD-EPIC video access rights are not replaced by this repository.

The automatic selector uses annotation-source declarations and geometry to build supervision from sampled training frames. Source terms for those benchmark annotations are documented in [DATA_LICENSE.md](DATA_LICENSE.md).
