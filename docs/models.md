# Models and environments

Download weights separately. [configs/models.json](../configs/models.json) records official repositories and fixed revisions for new runs; it does not establish bitwise equivalence to every historical author weight file.

| Role | Official model | Revision |
|---|---|---|
| Object naming | [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | 81a287ca484a5e71148f5beb7f367bb5286d70f9 |
| SFT / difficulty / GRPO / inference backbone | [Qwen3-VL-8B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking) | 92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b |
| Box-prompt segmentation | [SAM2.1 Hiera Large](https://huggingface.co/facebook/sam2.1-hiera-large) | 665f8e2ad61cf5f53d65644ff27c8ee525124610 |
| Local image editing | [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) | e8af80c9dd820ab07ee4171d024f03e5c4b3024b |

```bash
# Install the official Hugging Face CLI in your environment and authenticate locally.
hf auth login
python tools/download_models.py --destination /models       # plan only
python tools/download_models.py --destination /models --execute
```

FLUX.2-dev requires the reader's own gated access and acceptance of its [model license](https://huggingface.co/black-forest-labs/FLUX.2-dev/blob/main/LICENSE.md). Its model terms are separate from repository code and output permissions; review the noncommercial model conditions and required output review before distribution.

SAM2 uses a bbox prompt on the original image, following the [official image/box API](https://huggingface.co/docs/transformers/model_doc/sam2). The FLUX worker uses Flux2Pipeline, Mistral3 text encoding, Flux2Transformer2DModel, AutoencoderKLFlux2 and the model's scheduler. It first encodes prompts, then separately loads the editor; FLUX.1 is not substituted.

## Separate environments

The clean setup below uses Python 3.11 for CPU, naming, SAM, SFT and GRPO; use **Python 3.12 for FLUX** (NumPy 2.5.2 requires it). Install the CUDA-compatible PyTorch/torchvision wheels for your machine before GPU dependencies. Keep the following environments separate:

| Environment | Repository requirements | Extra setup |
|---|---|---|
| CPU orchestration/data/tests | requirements-cpu.txt | CPU torch wheel for loss/fake-model tests |
| Naming Qwen27B | requirements-naming.txt | Suitable GPU torch/torchvision |
| SAM2 | requirements-generation-sam.txt | Local SAM checkpoint |
| FLUX.2-dev | requirements-generation-flux.txt | Python 3.12; local complete diffusers model directory |
| SFT / profiling / inference | requirements.txt | Install extracted vendor/LLaMA-Factory |
| GRPO | requirements-grpo.txt | Install extracted vendor/EasyR1 |

After creating the environments in the [running guide](quickstart.md#environments-and-model-weights), use these commands from the repository root.

### Install the GPU environments

The GRPO stack builds FlashAttention and needs a compatible CUDA toolkit (`nvcc`) and C++ compiler. Install PyTorch before that build. The SAM and FLUX requirements include their CUDA wheel indexes.

```bash
"$SAYCAN_WORK/envs/naming/bin/python" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
"$SAYCAN_WORK/envs/naming/bin/python" -m pip install -r requirements-naming.txt
"$SAYCAN_WORK/envs/sam/bin/python" -m pip install -r requirements-generation-sam.txt
"$SAYCAN_WORK/envs/flux/bin/python" -m pip install -r requirements-generation-flux.txt
"$SAYCAN_WORK/envs/sft/bin/python" -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
"$SAYCAN_WORK/envs/grpo/bin/python" -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$SAYCAN_WORK/envs/grpo/bin/python" -m pip install setuptools wheel packaging ninja
"$SAYCAN_WORK/envs/grpo/bin/python" -m pip install --no-build-isolation -r requirements-grpo.txt
```

Install the extracted vendors as shown in the [running guide](quickstart.md#environments-and-model-weights). For another work directory, the equivalent commands are:

```bash
python tools/release_assets.py --group all --destination /work/saycan-assets
/envs/sft/bin/python -m pip install -r requirements.txt -e /work/saycan-assets/vendor/LLaMA-Factory
/envs/grpo/bin/python -m pip install -r requirements-grpo.txt
/envs/grpo/bin/python -m pip install --no-deps -e /work/saycan-assets/vendor/EasyR1
```

The dependency files record the collected stacks. GPU wheels, driver/build compatibility and native token budgets still require a reader-side GPU validation run. CPU tests do not certify these environments on a GPU.

The eight-A100 run reused Python 3.12 GPU environments. SFT, profiling and evaluation used torch 2.11.0+cu128, Transformers 5.8.0, PEFT 0.18.1 and Pillow 12.3.0 with the extracted LLaMA-Factory source. The clean SFT installation pins Pillow 11.3.0 to satisfy the bundled project's Gradio dependency. A fresh Python 3.11 environment passed the package consistency check, isolated framework import and two-process CPU collective. GRPO used torch 2.8.0, vLLM 0.11.0, Ray 2.48.0 and FlashAttention 2.8.3. The Python 3.11 GRPO dependency set was resolved separately.

The GRPO launcher compiles worker kernels in process-specific directories under the node's temporary directory. Set `TMPDIR` to a writable node-local filesystem if the system default points to shared storage. Keep checkpoints and model data on persistent storage.

On the tested single-node container, visible host memory was 960 GiB and `/dev/shm` was 10 GiB. The following settings allocated about 4 GiB for Ray's object store and allowed for cold worker imports. Adjust the memory fraction to match your container.

```bash
export PATH="$SAYCAN_WORK/envs/grpo/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=0.004
export RAY_worker_register_timeout_seconds=600
```

Edit configs/augmentation/fresh.json with local Python/model paths for naming, SAM and FLUX. Edit configs/pipeline.json with the CPU/SFT/GRPO/inference interpreters and 8B model path. The 27B naming model and 8B trainable backbone are separate roles.

Common augmentation and State-Verify use OpenAI-compatible `/chat/completions` endpoints with image inputs. Each route has an editable `model`, `base_url_env` and `api_key_env`; different routes may use different providers. The template retains paper-model request IDs `gemini-4-argon`, `claude-opus-5-5` and `kimi-k3`, but does not require those literal names. Configure the IDs accepted by your provider and any exact `returned_model_ids` aliases; unexpected response model identities are rejected. The default environment variables are `SAYCAN_API_BASE` and `SAYCAN_API_KEY`. See the [configuration example](quickstart.md#configure-paths-and-providers).

For the paper protocol, the common model is Gemini-4-Argon for Reason Filter, Gate1, best-two selection, placement and final review. Human, Claude, Kimi or Gemini changes only State-Verify. Human still needs the common API. Changing the actual model should be reported as a changed experiment, with its model/version and parameters recorded.
