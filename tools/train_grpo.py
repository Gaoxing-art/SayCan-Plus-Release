#!/usr/bin/env python3
"""Prepare/run ReFiD-GRPO or standard GRPO from matched current-run dual SFTs."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from core.grpo.preparation import prepare, verify_job, begin_execution


def run(jobfile):
    jobfile = Path(jobfile).resolve()
    m = begin_execution(jobfile)  # CPU verification and overwrite guard before GPU imports.
    # Triton immediately dlopens freshly compiled kernels. FUSE and similar
    # shared filesystems can delay visibility of the published shared object.
    with tempfile.TemporaryDirectory(prefix='saycan-grpo-') as kernel_cache:
        execute(jobfile, m, kernel_cache)


def execute(jobfile, m, kernel_cache):
    paths = [str(REPO / 'core/grpo'), str(REPO), m['vendor']]
    old = os.environ.get('PYTHONPATH')
    if old:
        paths.append(old)
    env = dict(VIG_FRAME_RUN_MANIFEST=str(jobfile), SAYCAN_GRPO_AUTO='1',
        SAYCAN_GRPO_KERNEL_CACHE=kernel_cache, TRITON_CACHE_DIR=str(Path(kernel_cache) / 'driver' / 'triton'),
        PYTHONPATH=os.pathsep.join(paths), VIG_RUN_REPORT_DIR=m['report_dir'],
        VIG_PREFLIGHT='1', TOKENIZERS_PARALLELISM='true', NCCL_DEBUG='WARN',
        VLLM_LOGGING_LEVEL='WARN', TORCH_NCCL_AVOID_RECORD_STREAMS='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:False', CUDA_DEVICE_MAX_CONNECTIONS='1',
        VLLM_ALLREDUCE_USE_SYMM_MEM='0')
    os.environ.update(env)
    from core.grpo.bootstrap import install
    install()
    import ray
    from omegaconf import OmegaConf
    from verl.trainer.config import PPOConfig
    from verl.trainer.main import Runner
    cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(PPOConfig()),
        OmegaConf.load(jobfile.parent / 'config.json')))
    cfg.deep_post_init()
    # EasyR1 multiplies prompt global_batch_size by rollout.n inside each
    # FSDPWorker, after distributed world-size initialization. Checking 32 here
    # would reject every valid run; checkpoint_hooks checks the resulting 32.
    if (cfg.worker.actor.global_batch_size != 8 or cfg.worker.rollout.n != 4
            or cfg.worker.actor.global_batch_size * cfg.worker.rollout.n != m['response_batch']
            or cfg.worker.actor.micro_batch_size_per_device_for_update != 4
            or cfg.trainer.n_gpus_per_node != m['world_size']):
        raise ValueError('Driver prompt/response batch differs from the locked GRPO recipe')
    try:
        ray.init(address='local', runtime_env={'env_vars': env}, include_dashboard=False)
        ray.get(Runner.remote().run.remote(cfg))
    finally:
        if ray.is_initialized():
            ray.shutdown()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='action', required=True)
    q = commands.add_parser('prepare', help='CPU only; binds new selection, matched SFTs and native runtime')
    q.add_argument('--method', choices=['GRPO', 'ReFiD-GRPO', 'ReFiD'], default='ReFiD-GRPO')
    for name in ['dataset', 'assets', 'model', 'frame-adapter', 'image-adapter', 'output']:
        q.add_argument('--' + name, type=Path, required=True)
    q.add_argument('--selection', type=Path, help='Defaults to the selected pool adjacent selection.json')
    q.add_argument('--world-size', type=int, choices=[4, 8], default=8)
    q.add_argument('--max-steps', type=int, choices=[1, 30, 60, 90], default=60,
                   help='Use 1 for a one-update checkpoint smoke test (default training run: 60)')
    q.add_argument('--experience-micro-batch', type=int, choices=[2, 4, 8], default=2)
    q.add_argument('--seed', type=int, default=20261006)
    q = commands.add_parser('run', help='Explicit GPU execution of a prepared job')
    q.add_argument('--job', type=Path, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.action == 'prepare':
        print(prepare(args))
    else:
        run(args.job)


if __name__ == '__main__':
    main()
