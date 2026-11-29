"""Download or verify the pinned IntentVideo files using their HF-relative paths."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

REPO = Path(__file__).resolve().parents[1]
SMOKE_TASK_IDS = (37, 52, 60, 70, 73, 82, 119)
SMOKE_PREFIX = 'smoke/a100-7/'
SMOKE_LABELS = SMOKE_PREFIX + 'image_labels.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_config(path):
    config = json.loads(Path(path).read_text())
    if set(config) != {'repo_id', 'revision', 'checksums_sha256'}:
        raise ValueError('Dataset config needs repo_id, immutable revision and checksums_sha256')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', config['repo_id']):
        raise ValueError('Invalid HF dataset repository ID')
    if not re.fullmatch(r'[0-9a-f]{40}', config['revision']):
        raise ValueError('Pin an immutable HF commit, not a branch or tag')
    if not re.fullmatch(r'[0-9a-f]{64}', config['checksums_sha256']):
        raise ValueError('Pin the SHA-256 of checksums.json')
    return config


def target(root, relative):
    path = PurePosixPath(relative)
    if (not relative or path.is_absolute() or '\\' in relative or '..' in path.parts
            or str(path) != relative or any(p.startswith('.') for p in path.parts)):
        raise ValueError('Unsafe dataset path: ' + relative)
    result = root.joinpath(*path.parts)
    if not result.resolve().is_relative_to(root):
        raise ValueError('Dataset path escapes through a symlink: ' + relative)
    if any(p.is_symlink() for p in [result, *result.parents] if p != root.parent):
        raise ValueError('Dataset paths must not use symlinks: ' + relative)
    return result


def fetch(config, root, names):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=config['repo_id'], repo_type='dataset',
                      revision=config['revision'], local_dir=root,
                      allow_patterns=names, max_workers=4)


def verify_files(config, root, entries, verify_only, fetcher):
    missing = []
    for name, info in entries.items():
        path = target(root, name)
        if not path.exists():
            missing.append(name)
        elif not path.is_file() or path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
            raise ValueError('Existing dataset file differs; preserve it and use a fresh directory: ' + name)
    if missing:
        if verify_only:
            raise FileNotFoundError(f'{len(missing)} dataset files missing; first: {missing[0]}')
        fetcher(config, root, missing)
        for name in missing:
            path, info = target(root, name), entries[name]
            if not path.is_file() or path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
                raise ValueError('Downloaded dataset file failed verification: ' + name)
    return len(missing)


def download(config_path, destination, *, include_videos=False, task_ids=None,
             include_smoke_cache=False, verify_only=False, fetcher=fetch):
    if include_smoke_cache:
        if task_ids is not None and sorted(task_ids) != list(SMOKE_TASK_IDS):
            raise ValueError('The A100 smoke cache requires exactly the seven smoke tasks')
        task_ids = list(SMOKE_TASK_IDS)
        include_videos = True
    config = load_config(config_path)
    root = Path(destination).resolve()
    manifest_path = target(root, 'checksums.json')
    if not manifest_path.exists():
        if verify_only:
            raise FileNotFoundError(manifest_path)
        root.mkdir(parents=True, exist_ok=True)
        fetcher(config, root, ['checksums.json'])
    if sha(manifest_path) != config['checksums_sha256']:
        raise ValueError('checksums.json differs from the pinned revision; use a fresh dataset directory')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('files'), dict):
        raise ValueError('Unsupported dataset checksum manifest')
    files = manifest['files']
    required = {'tasks.json', 'queries.csv', 'videos.csv', 'labels.json',
                'annotation_provenance/manifest.json'}
    if not required <= set(files):
        raise ValueError('Dataset snapshot lacks benchmark indexes or annotation provenance')
    selected = {}
    for name, info in files.items():
        target(root, name)
        if (not isinstance(info, dict) or type(info.get('bytes')) is not int or info['bytes'] < 0
                or not isinstance(info.get('sha256'), str)
                or not re.fullmatch(r'[0-9a-f]{64}', info['sha256'])):
            raise ValueError('Invalid checksum entry: ' + name)
        if not name.startswith('smoke/') and (include_videos or not name.startswith('videos/')):
            selected[name] = info
    downloaded = 0
    if task_ids is not None:
        if not task_ids or len(set(task_ids)) != len(task_ids) or any(type(t) is not int or t < 1 for t in task_ids):
            raise ValueError('Provide distinct positive task IDs')
        indexes = ['tasks.json', 'annotation_provenance/manifest.json']
        downloaded += verify_files(config, root, {n: files[n] for n in indexes}, verify_only, fetcher)
        tasks = json.loads((root / 'tasks.json').read_text())
        rows = tasks if isinstance(tasks, list) else tasks['results']
        lookup = {row['task_id']: row for row in rows}
        if not set(task_ids) <= lookup.keys():
            raise ValueError('Unknown task IDs in the pinned dataset')
        provenance = json.loads((root / indexes[1]).read_text())
        histories = {row['task_id']: row['path'] for row in provenance['tasks']}
        names = set(required)
        if include_smoke_cache:
            if SMOKE_LABELS not in files:
                raise ValueError('The pinned dataset lacks the A100 smoke image labels')
            names.update(name for name in files if name.startswith(SMOKE_PREFIX))
        for tid in task_ids:
            row = lookup[tid]
            names.update([row['annotation_path'], row['data_meta_path']])
            if row['split'].lower() == 'train':
                names.add('annotation_provenance/' + histories[tid])
            if include_videos:
                names.add(row['video_path'])
        if not names <= files.keys():
            raise ValueError('Requested task references files outside the pinned checksum manifest')
        selected = {name: files[name] for name in sorted(names)}
    downloaded += verify_files(config, root, selected, verify_only, fetcher)
    return dict(status='VERIFIED', repo_id=config['repo_id'], revision=config['revision'],
                root=str(root), files=len(selected) + 1, downloaded_files=downloaded,
                includes_videos=include_videos, includes_smoke_cache=include_smoke_cache, **({'task_ids': sorted(task_ids)} if task_ids is not None else {}),
                bytes=sum(x['bytes'] for x in selected.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=REPO/'configs/dataset.json')
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--include-videos', action='store_true', help='Also download all 832 videos (54.42 GiB)')
    parser.add_argument('--include-smoke-cache', action='store_true',
                        help='Download the seven acceptance videos, matching annotations, labels and images')
    parser.add_argument('--task-ids', type=int, nargs='+', help='Download only the source files for these tasks')
    parser.add_argument('--verify-only', action='store_true', help='Verify local files without network access')
    args = parser.parse_args()
    print(json.dumps(download(args.config, args.destination, include_videos=args.include_videos,
                              task_ids=args.task_ids, include_smoke_cache=args.include_smoke_cache,
                              verify_only=args.verify_only), indent=2))
