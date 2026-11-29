"""Export a committed GRPO checkpoint, or verify its inference bundle after transfer."""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from core.inference.bundle import export_bundle, verify_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export', help='Verify the original run and export both adapters')
    export.add_argument('--grpo-job', type=Path, required=True)
    export.add_argument('--frame-adapter', type=Path, required=True, help='Committed actor/lora_adapter directory')
    export.add_argument('--image-adapter', type=Path, required=True)
    export.add_argument('--model', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--source-repo', type=Path, default=REPO, help='Original training code checkout')
    verify = commands.add_parser('verify', help='Verify a transferred bundle and its local backbone')
    verify.add_argument('--bundle', type=Path, required=True)
    verify.add_argument('--model', type=Path, required=True)
    verify.add_argument('--expected-sha256', help='Manifest digest obtained from the exporter')
    args = parser.parse_args()
    if args.command == 'export':
        result = export_bundle(args.grpo_job, args.model, args.frame_adapter, args.image_adapter,
                               args.output, source_repo=args.source_repo)
    else:
        result = verify_bundle(args.bundle, args.model, args.expected_sha256)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
