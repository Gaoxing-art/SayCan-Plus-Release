"""Independent process workers and strict ordered merging for full evaluation."""
import json
import fcntl
import hashlib
import inspect
import multiprocessing
from pathlib import Path
import time


def partition(rows, devices, workers_per_gpu):
    if (not devices or len(set(devices)) != len(devices)
            or type(workers_per_gpu) is not int or workers_per_gpu < 1):
        raise ValueError('Distinct GPU IDs and a positive workers-per-gpu are required')
    ids = [r['record_id'] for r in rows]
    if not ids:
        raise ValueError('At least one inference record is required')
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate input record IDs')
    slots = list(devices) * workers_per_gpu
    slots = slots[:len(rows)]
    return [(device, rows[i::len(slots)]) for i, device in enumerate(slots)]


def merge(rows, paths):
    found = {}
    for path in paths:
        for row in json.loads(Path(path).read_text()):
            rid = row['record_id']
            if rid in found:
                raise ValueError('Duplicate worker prediction: ' + str(rid))
            found[rid] = row
    expected = [r['record_id'] for r in rows]
    if set(found) != set(expected):
        raise ValueError('Worker predictions do not cover exactly the input records')
    return [found[rid] for rid in expected]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _atomic(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def _run_one(worker, worker_args, rows, device, path):
    worker(worker_args, rows, device, path)
    # Seal only complete, valid shards. Interrupted shards are recomputed on retry.
    merge(rows, [path])
    _atomic(path.with_suffix('.done.json'), {'sha256': _sha(path), 'records': len(rows)})


def run_workers(rows, devices, workers_per_gpu, output, worker, worker_args, *, run_context=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    shards = partition(rows, devices, workers_per_gpu)
    folder = output.with_suffix('.workers')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix('.workers.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Inference is already running for this output') from error
        return _run_locked(rows, shards, devices, workers_per_gpu, output, folder,
                           worker, worker_args, run_context)


def _run_locked(rows, shards, devices, workers_per_gpu, output, folder, worker, worker_args, run_context):
    if output.exists():
        raise FileExistsError(output)
    if folder.is_symlink():
        raise ValueError('Inference worker directory must not be a symlink')
    identity = dict(schema_version=1, rows_sha256=_digest(rows), devices=devices,
                    workers_per_gpu=workers_per_gpu, context=run_context,
                    worker=worker.__module__ + '.' + worker.__qualname__,
                    worker_source_sha256=_sha(inspect.getsourcefile(worker)),
                    coordinator_sha256=_sha(__file__))
    manifest = folder / 'run.json'
    if folder.exists():
        if not manifest.is_file() or manifest.is_symlink():
            raise ValueError('Unowned worker directory; choose a new output path')
        if json.loads(manifest.read_text()) != identity:
            raise ValueError('Inference inputs, model settings or worker code changed')
    else:
        folder.mkdir()
        _atomic(manifest, identity)
    if run_context is not None:
        _atomic(output.with_suffix('.lineage.json'), run_context)
    context = multiprocessing.get_context('spawn')
    processes, paths, resumed = [], [], 0
    try:
        for index, (device, subset) in enumerate(shards):
            path = folder / (str(index) + '.json'); paths.append(path)
            receipt = path.with_suffix('.done.json')
            if path.is_symlink() or receipt.is_symlink():
                raise ValueError('Inference shard must not be a symlink')
            if receipt.exists():
                expected = {'sha256': _sha(path), 'records': len(subset)}
                if json.loads(receipt.read_text()) != expected:
                    raise ValueError('Completed inference shard changed')
                merge(subset, [path])
                resumed += 1
                continue
            p = context.Process(target=_run_one, args=(worker, worker_args, subset, device, path))
            p.start(); processes.append(p)
        while any(p.is_alive() for p in processes):
            failed = [p for p in processes if p.exitcode not in (None, 0)]
            if failed:
                raise RuntimeError('Inference worker failed; shard outputs retained in ' + str(folder))
            time.sleep(0.1)
        if any(p.exitcode != 0 for p in processes):
            raise RuntimeError('Inference worker failed; shard outputs retained in ' + str(folder))
        combined = merge(rows, paths)
        tmp = output.with_suffix('.tmp')
        tmp.write_text(json.dumps(combined, ensure_ascii=False, indent=2)+'\n')
        tmp.replace(output)
        return dict(records=len(combined), workers=len(shards), resumed_workers=resumed,
                    workers_per_gpu=workers_per_gpu, devices=devices)
    finally:
        for p in processes:
            if p.is_alive(): p.terminate()
        for p in processes: p.join()
