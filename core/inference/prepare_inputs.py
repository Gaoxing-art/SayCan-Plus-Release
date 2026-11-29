"""Prepare original image-worker inputs from predicted frames, without GT routing."""
import argparse
import copy
import hashlib
import json
from pathlib import Path


WORKER_KEYS = {
    'record_id', 'task_id', 'query_id', 'target_category', 'query',
    'input_frame', 'unreachable_single_frame',
}


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def strict_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError('duplicate JSON key')
            out[key] = value
        return out
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def selected_frame(raw, frames):
    try:
        value = strict_json(raw)
        if not isinstance(value, dict) or set(value) != {'frame_id'}:
            raise ValueError('frame-only schema required')
        fid = value['frame_id']
        if fid is None:
            return None, 'legal_null'
        if not isinstance(fid, str):
            raise ValueError('frame identifier must be a string')
        matches = [frame for frame in frames if frame['sample_id'] == fid]
        if len(matches) != 1:
            raise ValueError('frame outside supplied manifest')
        return copy.deepcopy(matches[0]), 'selected'
    except (ValueError, TypeError, KeyError) as exc:
        return None, 'invalid: ' + str(exc)


def prepare(source, predictions):
    assert len(source) == len({row['record_id'] for row in source})
    by_id = {row['record_id']: row for row in predictions}
    assert len(predictions) == len(by_id) == len(source)
    assert set(by_id) == {row['record_id'] for row in source}
    workers, routing = [], []
    adapters = {row['adapter_sha256'] for row in predictions}
    identities = {row['job_identity'] for row in predictions}
    assert len(adapters) == len(identities) == 1
    for row in source:
        prediction = by_id[row['record_id']]
        assert prediction['target_category'] == row['target_category']
        frame, reason = selected_frame(prediction['raw_output'], row['manifest']['frames'])
        # No annotated frame, object name, bbox, or correctness flag is inspected.
        worker = {key: copy.deepcopy(row[key]) for key in (
            'record_id', 'task_id', 'query_id', 'target_category', 'query')}
        worker.update(input_frame=frame, unreachable_single_frame=frame is None)
        assert set(worker) == WORKER_KEYS
        workers.append(worker)
        routing.append({'record_id': row['record_id'], 'reason': reason,
                        'selected_frame_id': None if frame is None else frame['sample_id']})
    return workers, {'records': len(source), 'selector_adapter_sha256': next(iter(adapters)),
                     'selector_job_identity': next(iter(identities)), 'routing': routing,
                     'routing_uses_GT': False,
                     'null_or_invalid_selector': sum(row['input_frame'] is None for row in workers),
                     'all_records_retained': True,
                     'worker_unreachable_flag_means_no_predicted_frame_only': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    workers, audit = prepare(json.loads(args.source.read_text()),
                             json.loads(args.predictions.read_text()))
    audit.update(source_path=str(args.source), source_sha256=sha(args.source),
                 predictions_path=str(args.predictions), predictions_sha256=sha(args.predictions),
                 helper_sha256=sha(__file__), status='PREPARED_NO_GPU_INFERENCE')
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in [('query_only.json', workers), ('routing_audit.json', audit)]:
        path = args.output / name
        if path.exists():
            assert json.loads(path.read_text()) == value, 'Refusing to change prepared inputs'
        else:
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in audit.items() if key != 'routing'},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
