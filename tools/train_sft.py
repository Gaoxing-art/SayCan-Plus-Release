"""Prepare staged SFT from this run's generated labels; execute explicitly."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from core.training.preparation import prepare, verify_job


def execute(job):
    job = Path(job).resolve()
    spec = verify_job(job)
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nproc_per_node', str(spec['world_size']),
               str(REPO / 'core/training/train_release.py'), '--job', str(job)]
    print(json.dumps(dict(command=command, GPU_work=True)), flush=True)
    return subprocess.run(command, cwd=REPO).returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare', help='CPU only; no model loading')
    p.add_argument('--stage', choices=['image', 'frame'], required=True)
    p.add_argument('--dataset', type=Path, required=True, help='New run ShareGPT JSON')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--image-parent', type=Path)
    p.add_argument('--image-data-origin', choices=['reader_generated', 'cached'],
                   help='Image SFT provenance; Frame SFT inherits its parent’s origin')
    p.add_argument('--run-name', default='all-new')
    p.add_argument('--recipe', choices=['base','human','gemini','claude','kimi'], default='base')
    p.add_argument('--world-size', type=int, help='Default: 8 GPUs')
    p.add_argument('--micro-batch', type=int, help='Default: preserve effective batch 8')
    p.add_argument('--accumulation', type=int, help='Default: preserve effective batch 8')
    p.add_argument('--seed', type=int, help='Default: original SFT seed 20261004')
    p = sub.add_parser('execute')
    p.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(dict(job=str(prepare(args)), GPU_work=False)))
    else:
        raise SystemExit(execute(args.job))
