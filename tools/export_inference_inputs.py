"""Project new benchmark rows to GT-free model inputs; no frozen target lookup."""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from core.inference.dual_adapter import worker_input


def validation_rows(rows_path):
    rows = json.loads(Path(rows_path).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected nonempty positive rows from build_benchmark_inputs.py')
    if len({row['record_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate evaluation record IDs')
    if any('gt_slot' not in row for row in rows):
        raise ValueError('Evaluation rows must carry GT; use inference/*_positive.json for the worker')
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows', type=Path, required=True, help='This run eval/val.json or eval/test.json')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    rows = [worker_input(row) for row in validation_rows(args.rows)]
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(records=len(rows), GT_in_output=False, new_GPU_work=False)))
