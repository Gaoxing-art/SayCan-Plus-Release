"""Rebuild frame supervision/reward/evaluation inputs directly from raw CVAT."""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from core.data_preparation import build_benchmark_inputs, materialize, verify_build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['plan', 'build', 'verify', 'materialize'], default='plan')
    parser.add_argument('--benchmark-root', type=Path)
    parser.add_argument('--tasks', type=Path, help='Defaults to BENCHMARK_ROOT/tasks.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--videos-root', type=Path)
    parser.add_argument('--annotation-provenance',type=Path,
        help='Original raw annotation origin/history root; defaults to BENCHMARK_ROOT/annotation_provenance')
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], default=['train', 'val', 'test'])
    parser.add_argument('--task-ids', nargs='+', type=int,
                        help='Build a smoke subset from the original task and provenance indexes')
    parser.add_argument('--frame-cap', type=int, default=32)
    parser.add_argument('--lookback-seconds', type=float, default=135.0)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.mode in {'plan', 'build'}:
        if args.benchmark_root is None:
            parser.error('--benchmark-root is required for plan/build')
        result = build_benchmark_inputs(args.benchmark_root, args.tasks or args.benchmark_root/'tasks.json', args.output, videos_root=args.videos_root,
            splits=args.splits, frame_cap=args.frame_cap, lookback_seconds=args.lookback_seconds,
            seed=args.seed, provenance_root=args.annotation_provenance,
            task_ids=args.task_ids)
        print(json.dumps({'status': result['status'], 'counts': result['counts'], 'model_calls': 0, 'pixels_loaded': False}))
    elif args.mode == 'verify':
        result = verify_build(args.output)
        print(json.dumps({'status': 'VERIFIED', 'counts': result['counts']}))
    else:
        result = materialize(args.output, videos_root=args.videos_root)
        print(json.dumps({'status': result['status'], 'decoded_frames': len(result['frames'])}))


if __name__ == '__main__':
    main()
