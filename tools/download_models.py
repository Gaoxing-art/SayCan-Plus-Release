"""Plan official model downloads; download weights only with --execute."""
import argparse
import json
from pathlib import Path
import shlex

REPO = Path(__file__).resolve().parents[1]


def plan(destination, selected='all'):
    models = json.loads((REPO / 'configs/models.json').read_text())['models']
    names = list(models) if selected == 'all' else [selected]
    rows = []
    for name in names:
        model = models[name]
        target = Path(destination).resolve() / model['local_subdirectory']
        command = ['hf', 'download', model['repo_id'], '--revision', model['revision'],
                   '--local-dir', str(target)]
        for pattern in model['allow_patterns']:
            command.extend(['--include', pattern])
        rows.append(dict(name=name, **model, destination=str(target), command=shlex.join(command)))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--model', choices=['all', 'naming', 'backbone', 'sam', 'flux'], default='all')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    jobs = plan(args.destination, args.model)
    if not args.execute:
        print(json.dumps(dict(status='PLAN_ONLY', model_downloaded=False, downloads=jobs), indent=2))
    else:
        import subprocess
        for job in jobs:
            subprocess.run(shlex.split(job['command']), check=True)
            print(json.dumps(dict(status='DOWNLOADED', model=job['repo_id'],
                revision=job['revision'], destination=job['destination'])), flush=True)
