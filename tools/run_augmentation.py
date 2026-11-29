"""Prepare or explicitly execute a fresh original-Train State-Verify comparison."""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    from core.augmentation import protocol, pipeline
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare', help='CPU annotation/configuration preparation only')
    prepare.add_argument('--dataset', type=Path, required=True, help='Hugging Face dataset root')
    prepare.add_argument('--tasks', type=Path, help='Defaults to DATASET/tasks.json')
    prepare.add_argument('--config', type=Path, default=REPO / 'configs/augmentation/fresh.json')
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--benchmark-build',type=Path,required=True,
        help='Verified paper-selector benchmark build supplying canonical READY scenes')
    prepare.add_argument('--task-ids', nargs='+', type=int, help='Explicit IDs matching a bounded benchmark build; augmentation uses its Train tasks')
    prepare.add_argument('--verifiers', nargs='+', choices=['gemini', 'claude', 'kimi', 'human'],
                         help='Freeze selected State-Verify routes for this new run; defaults to the configured paper route (Human)')
    materialize = sub.add_parser('materialize', help='Decode requested raw Train frames; no API or GPU')
    materialize.add_argument('--output', type=Path, required=True)
    materialize.add_argument('--videos', type=Path, required=True)
    human_queue = sub.add_parser('human-queue', help='Write blinded State-Verify queue/template; no model requests')
    human_queue.add_argument('--output', type=Path, required=True)
    human_import = sub.add_parser('human-import', help='Validate/freeze this run human/reviews.json; no requests')
    human_import.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('run', help='Plan only unless --execute is present')
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--stage', choices=['naming', 'common', 'state', 'render', 'all'], default='all')
    run.add_argument('--gpu', default='0')
    run.add_argument('--execute', action='store_true', help='Enable paid model requests and local SAM/FLUX workers')
    args = parser.parse_args()
    if args.command == 'prepare':
        manifest = protocol.prepare(args.dataset, args.tasks or args.dataset/'tasks.json', args.config, args.output,
                                    benchmark_build=args.benchmark_build,active_verifiers=args.verifiers,
                                    benchmark_root=args.dataset, task_ids=args.task_ids)
        result = dict(status='PREPARED', protocol_hash=manifest['protocol_hash'],
                      active_verifiers=manifest['config']['active_verifiers'], API_calls=0, GPU_started=False)
    elif args.command == 'materialize':
        result = pipeline.materialize(args.output, args.videos)
    elif args.command in {'human-queue', 'human-import'}:
        from core.augmentation.human import prepare_queue, load_decisions
        manifest = protocol.verify(args.output)
        prefix = pipeline.load_prefix(args.output, manifest)
        queue = prepare_queue(args.output, manifest, prefix)
        if args.command == 'human-import':
            decisions = load_decisions(args.output, manifest, prefix)
            result = dict(status='HUMAN_REVIEW_IMPORTED', cases=len(decisions), API_calls=0, GPU_started=False)
        else:
            result = dict(status='HUMAN_QUEUE_READY', queue=str(args.output / 'human/queue.json'), API_calls=0, GPU_started=False)
    else:
        result = pipeline.run(args.output, stage=args.stage, execute=args.execute, gpu=args.gpu)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    from core.augmentation.human import HumanReviewRequired
    from core.augmentation.naming import NamingRequired
    try:
        main()
    except HumanReviewRequired as error:
        print(json.dumps(dict(status='AWAITING_HUMAN_REVIEW', explanation=str(error), API_calls_in_human_import=0), ensure_ascii=False))
        raise SystemExit(3)
    except NamingRequired as error:
        print(json.dumps(dict(status='AWAITING_QWEN_NAMING', explanation=str(error)), ensure_ascii=False))
        raise SystemExit(4)

