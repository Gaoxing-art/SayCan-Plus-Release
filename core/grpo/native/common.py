"""Current-run bindings. No author machine, historical data or model defaults."""
from pathlib import Path
import hashlib
import json
import os

ROOT = ACTOR = IMAGE = VENDOR = None
ACTOR_SHA = IMAGE_SHA = None
WORLD_SIZE = None
GPU_IDS = None
_manifest = None


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp-' + str(os.getpid()))
    with tmp.open('w') as f:
        f.write(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def freeze(p, x):
    if Path(p).exists():
        if read(p) != x:
            raise ValueError('Frozen artifact changed: ' + str(p))
    else:
        atomic(p, x)


def configure(manifest):
    global ROOT, ACTOR, IMAGE, VENDOR, ACTOR_SHA, IMAGE_SHA, WORLD_SIZE, GPU_IDS, _manifest
    if _manifest is not None and _manifest != manifest:
        raise ValueError('Cannot bind two GRPO jobs in one process')
    _manifest = manifest
    ROOT = Path(manifest['run_root'])
    ACTOR, IMAGE, VENDOR = (Path(manifest[k]) for k in ('frame_adapter', 'image_adapter', 'vendor'))
    ACTOR_SHA, IMAGE_SHA = manifest['initial_adapter_sha256'], manifest['frozen_image_adapter_sha256']
    WORLD_SIZE = manifest['world_size']
    GPU_IDS = ','.join(map(str, range(WORLD_SIZE)))


def code_locks():
    if _manifest is None:
        raise RuntimeError('GRPO manifest has not been bound')
    return dict(_manifest['code_lock'])


def verify_inputs():
    if _manifest is None:
        raise RuntimeError('GRPO manifest has not been bound')
    from core.grpo.preparation import verify_job
    return verify_job(ROOT / 'job.json')
