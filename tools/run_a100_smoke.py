"""Run the seven-video acceptance recipe from the pinned Hugging Face snapshot."""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.download_dataset import download, SMOKE_LABELS, SMOKE_TASK_IDS
from tools.run_pipeline import load_config, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True, help='Extracted runtime vendors')
    parser.add_argument('--model', type=Path, required=True, help='Pinned Qwen3-VL-8B-Thinking directory')
    parser.add_argument('--sft-python', required=True, help='SFT, profiling and inference interpreter')
    parser.add_argument('--grpo-python', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true', help='Train and evaluate after offline input verification')
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    download(REPO / 'configs/dataset.json', dataset, include_smoke_cache=True, verify_only=True)
    config = load_config(
        REPO / 'configs/pipeline.json', dataset=str(dataset), assets=str(args.assets.resolve()),
        model=str(args.model.resolve()), cpu_python=sys.executable,
        sft_python=args.sft_python, inference_python=args.sft_python, grpo_python=args.grpo_python,
        cached_image_labels=str(dataset / SMOKE_LABELS), task_ids=list(SMOKE_TASK_IDS),
        verifiers=['human'], grpo_steps=1, profile_max_new_tokens=256, profile_thinking_token_budget=128,
    )
    print(json.dumps(run(config, args.output, execute=args.execute), indent=2))


if __name__ == '__main__':
    main()
