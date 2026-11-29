"""Metadata-only raw CVAT → causal frame supervision, rewards and eval inputs.

The original full trusted-source/geometry/slot selection is recomputed from
raw annotations and their annotation-origin evidence. Old chosen targets are
never inputs. Data sizes follow actual inputs, without historical count gates.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from core.preparation import staged_directory
from pathlib import Path

from core.evaluation import official_evaluator as official
from .geometry_selection import select_legacy_target
from .provenance import AnnotationProvenance

REPO = Path(__file__).resolve().parents[2]
POLICY = {
    'version': 'raw-uniform32-trusted-geometry-v4',
    'sampling': 'Official endpoint-inclusive prefix-uniform, last 135 seconds, cap 32 by default; sampling never consults GT.',
    'episode': 'Raw query/object/category annotation is the latest-state episode; visibility gaps and occlusion do not create transitions.',
    'boxes': 'Official finite positive-area annotations, retained occlusions; reject frames outside raw metadata/deleted frames. No interpolation.',
    'sft_target': 'Select each track representative from current causal sampled GT using annotation origin and geometry, then rank track representatives within the slot.',
    'grpo_pool': 'Structural candidate pool only: reachable positive Train slots with at least one incorrect provided frame. New SFT2 greedy+4-sample difficulty profiling/selection required before GRPO.',
    'missing_category': 'Retained in all-category GT-free inference; excluded from positive-only evaluation and training.',
    'unreachable_positive': 'Retained in positive evaluation denominator; excluded from SFT and GRPO with explicit reason.',
    'model_frame_judge': False,
    'annotation_origin_evidence_used': True,
    'preselected_SFT_targets_or_augmentation_used': False,
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _integer(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value:
        raise ValueError('Invalid integer ' + name)
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError('Invalid integer ' + name)
    return value


def _inside(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Expected a portable relative input path')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Input path escapes root')
    return path


def _code_paths():
    return [REPO/'core/preparation.py', Path(__file__).resolve(), Path(__file__).with_name('__init__.py'),
        Path(__file__).with_name('geometry_selection.py'),
        Path(__file__).with_name('provenance.py'),
        Path(official.__file__).resolve(), REPO/'tools/build_benchmark_inputs.py',
        REPO/'data/prompts/frame_system.txt']


def _messages(row, prompt):
    messages = official.build_multimodal_messages(row['query'], row['manifest']['frames'],
        lambda frame: {'type': 'image', 'image': frame['path']}, row['gt_slot']['category'])
    messages[0]['content'] = [{'type': 'text', 'text': prompt.replace('{target_category}', row['target_category'])}]
    return messages


def _worker(row):
    # Keep this local projection deliberately small: no GT, selected targets,
    # provenance, object names or raw source attributes enter model prompts.
    return {
        'record_id': row['record_id'], 'task_id': row['task_id'], 'query_id': row['query_id'],
        'target_category': row['target_category'],
        'query': {k: row['query'][k] for k in ['task_id', 'query_id', 'query_text', 'query_timestamp']},
        'manifest': {'frames': [{k: frame[k] for k in ['sample_id', 'original_frame_idx', 'timestamp', 'path', 'width', 'height']}
                                for frame in row['manifest']['frames']]},
    }


def _video(task, meta, videos_root):
    tid = task['task_id']
    if meta.get('frame_filter'):
        raise ValueError(f'Nontrivial CVAT frame_filter needs explicit coordinate mapping: task {tid}')
    size = _integer(meta.get('size', task.get('frames')), 'video size', 1)
    start = _integer(meta.get('start_frame', 0), 'start_frame', 0)
    stop = _integer(meta.get('stop_frame', start+size-1), 'stop_frame', start)
    if stop-start+1 != size:
        raise ValueError(f'Raw frame range/size disagree: task {tid}')
    dims = (meta.get('frames') or [{}])[0]
    width, height = (_integer(dims.get(k, task.get(k)), k, 1) for k in ['width', 'height'])
    for key, observed in [('width', width), ('height', height), ('frames', size)]:
        if key in task and _integer(task[key], key, 1) != observed:
            raise ValueError(f'Portable and raw metadata disagree: task {tid} {key}')
    fps = task.get('fps')
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'Explicit positive fps required: task {tid}')
    video_path = str(task.get('video_path', ''))
    if not video_path:
        raise ValueError(f'Portable video_path required: task {tid}')
    actual = str(_inside(videos_root, video_path)) if videos_root is not None else video_path
    return official.VideoMeta(tid, str(task.get('name', Path(video_path).name)), str(tid),
        video_path, actual, float(fps), 'portable raw task metadata', size,
        size/float(fps), start, stop, width, height)


def build_benchmark_inputs(benchmark_root, tasks_path, output, *, videos_root=None,
                           splits=('train', 'val', 'test'), frame_cap=32,
                           lookback_seconds=135.0, seed=0,
                           provenance_root=None, task_ids=None):
    """Write a new locked CPU build. No video pixels or model APIs are read.

    ``videos_root`` contains the relative ``video_path`` entries from tasks.json,
    normally a directory with ``videos/`` beneath it. It is optional until the
    separate materialize action. Every query in the selected splits is included.
    """
    root, tasks_path, output = Path(benchmark_root).resolve(), Path(tasks_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    videos_root = None if videos_root is None else Path(videos_root).resolve()
    frame_cap = _integer(frame_cap, 'frame_cap', 1)
    if frame_cap > 32:
        raise ValueError('Frame SFT/GRPO protocol supports at most 32 provided frames')
    seed = _integer(seed, 'seed', 0)
    if isinstance(lookback_seconds, bool) or not math.isfinite(lookback_seconds) or lookback_seconds <= 0:
        raise ValueError('lookback_seconds must be finite and positive')
    splits = tuple(sorted(set(splits)))
    if not splits or not set(splits) <= {'train', 'val', 'test'}:
        raise ValueError('Explicit train/val/test split selection required')
    raw_tasks = read(tasks_path)
    raw_tasks = raw_tasks if isinstance(raw_tasks, list) else raw_tasks.get('results')
    if not isinstance(raw_tasks, list):
        raise ValueError('tasks.json must contain a results list')
    requested_ids = None if task_ids is None else set(task_ids)
    if requested_ids is not None and (not requested_ids or len(requested_ids) != len(task_ids)
                                 or any(type(t) is not int or t <= 0 for t in requested_ids)):
        raise ValueError('Provide distinct positive task IDs')
    tasks, seen, train_ids = [], set(), set()
    for raw in raw_tasks:
        tid = _integer(raw.get('task_id', raw.get('id')), 'task_id', 1)
        split = str(raw.get('split', '')).strip().casefold()
        if tid in seen or split not in {'train', 'val', 'test'}:
            raise ValueError('Duplicate task or invalid explicit split')
        seen.add(tid)
        if split=='train':train_ids.add(tid)
        if split in splits and (requested_ids is None or tid in requested_ids):
            tasks.append({**raw, 'task_id': tid, 'split': split})
    if requested_ids is not None and requested_ids != {task['task_id'] for task in tasks}:
        raise ValueError('Requested task IDs are missing or outside the chosen splits')
    if not tasks:
        raise ValueError('No selected tasks')
    code_locks = {str(p): sha(p) for p in _code_paths()}
    sources = {str(tasks_path): sha(tasks_path)}
    provenance=None
    if any(t['split']=='train' for t in tasks):
        provenance=AnnotationProvenance(provenance_root or root/'annotation_provenance',train_ids)
    labels_path = _inside(root, 'labels.json')
    sources[str(labels_path)] = sha(labels_path)
    schema = official.build_label_schema(labels_path)
    prompt = (REPO/'data/prompts/frame_system.txt').read_text().rstrip('\n')
    per_split = {split: [] for split in splits}
    excluded, parse_audit = [], []
    # Parse one task at a time so the full 832-task raw annotation corpus need
    # not be expanded in memory at once. No historical lists are consulted.
    for task in sorted(tasks, key=lambda x: x['task_id']):
        tid, split = task['task_id'], task['split']
        annotation = _inside(root, task.get('annotation_path', f'annotations/task_{tid}.json'))
        metadata = _inside(root, task.get('data_meta_path', f'data_meta/task_{tid}.json'))
        sources.update({str(annotation): sha(annotation), str(metadata): sha(metadata)})
        meta = read(metadata)
        video = _video(task, meta, videos_root)
        skipped = []
        queries, boxes, _ = official.parse_annotations([annotation], schema, {tid: video}, False, skipped)
        # A parser rejection cannot silently change a query split/denominator.
        bad_queries = [x for x in skipped if x.get('stage') in {'annotation', 'query_parse'}]
        if bad_queries:
            raise ValueError(f'Invalid raw query input for task {tid}: {bad_queries}')
        parse_audit.extend(skipped)
        deleted = {_integer(x, 'deleted_frame', 0) for x in meta.get('deleted_frames') or []}
        included = meta.get('included_frames')
        included = None if included is None else {_integer(x, 'included_frame', 0) for x in included}
        valid_boxes = []
        for box in boxes:
            if not video.start_frame <= box.frame_idx <= video.stop_frame or box.frame_idx in deleted or included is not None and box.frame_idx not in included:
                excluded.append({'task_id': tid, 'query_id': box.query_id, 'category': box.category.upper(), 'stage': 'raw_box',
                    'reason': 'unavailable_frame', 'track_id': box.track_id, 'frame_index': box.frame_idx})
            else:
                valid_boxes.append(box)
        for query in sorted(queries, key=lambda q: (q.query_frame, q.query_id)):
            if query.query_frame in deleted or included is not None and query.query_frame not in included:
                raise ValueError(f'Query is on an unavailable frame: task {tid} query {query.query_id}')
            sampled = official.sample_prefix_uniform(video, query, frame_cap, lookback_seconds, 'prefix')
            sampled_ids = sampled.pop('sampled_frame_ids')
            timestamps = sampled.pop('sampled_timestamps')
            # Sampling remains GT independent. A deleted sampled image is a
            # missing media input, not permission to shift onto a GT frame.
            if any(f in deleted or included is not None and f not in included for f in sampled_ids):
                raise ValueError(f'Uniform sampling hits unavailable raw frame: task {tid} query {query.query_id}')
            common = {'task_id': tid, 'task_name': video.task_name, 'video_id': video.video_id,
                'query_id': query.query_id, 'query_frame': query.query_frame, 'query_timestamp': query.query_timestamp,
                'query_relative_position': query.query_relative_position, 'video_duration': video.duration_seconds,
                'video_total_frames': video.total_frames, 'video_fps': video.fps, 'video_width': video.width,
                'video_height': video.height, 'video_start_frame': video.start_frame, 'actual_video_path': video.actual_video_path}
            frames = [{'sample_id': f'F{i:03d}', 'original_frame_idx': frame, 'relative_video_frame_idx': frame-video.start_frame,
                'timestamp': timestamp, 'path': str(output/f'media/frames/task_{tid}/frame_{frame:08d}.png'),
                'width': video.width, 'height': video.height} for i, (frame, timestamp) in enumerate(zip(sampled_ids, timestamps))]
            manifest = {**common, 'context_mode': 'prefix', 'frame_cap': frame_cap, 'sampling': sampled, 'frames': frames}
            slots = official.aggregate_gt_slots([query], valid_boxes, {(tid, query.query_id): manifest})
            per_split[split].append((query, {**common, 'query_text': query.query_text}, manifest, slots, valid_boxes))
    sft, grpo, targets, request_map = [], [], [], {}
    products, stats = {}, {}
    for split, entries in per_split.items():
        positives, all_inputs, positive_inputs = [], [], []
        for query, qrow, manifest, slots, boxes in entries:
            key = query.task_id
            if key not in request_map:
                task = next(t for t in tasks if t['task_id'] == key)
                request_map[key] = {**{k: manifest[k] for k in ['task_id', 'actual_video_path', 'video_start_frame', 'video_total_frames', 'video_fps', 'video_width', 'video_height']},
                    'video_path': task['video_path'], 'video_bytes': task.get('video_bytes'), 'frames': {}}
            for f in manifest['frames']:
                request_map[key]['frames'][f['original_frame_idx']] = f
            for slot in slots:
                category = slot['category'].upper()
                rid = f'T{query.task_id:04d}_Q{query.query_id}_{category}'
                row = {'record_id': rid, 'task_id': query.task_id, 'query_id': query.query_id,
                    'target_category': category, 'query': qrow, 'manifest': manifest, 'gt_slot': slot}
                projected = _worker(row)
                all_inputs.append(projected)
                if not slot['gt_present']:
                    excluded.append({'id': rid, 'task_id': query.task_id, 'query_id': query.query_id,
                        'category': category, 'stage': 'positive_pool', 'reason': 'missing_category'})
                    continue
                positives.append(row)
                positive_inputs.append(projected)
                if split != 'train':
                    continue
                by_original = {f['original_frame_idx']: f for f in manifest['frames']}
                choices = [b for b in boxes if b.query_id == query.query_id and b.category == slot['category'] and b.frame_idx in by_original]
                legal = [f['sample_id'] for f in manifest['frames'] if any(b.frame_idx == f['original_frame_idx'] for b in choices)]
                if not legal:
                    excluded.append({'id': rid, 'stage': 'train', 'reason': 'positive_unreachable'})
                    continue
                causal = [b for b in boxes if b.query_id == query.query_id and b.category == slot['category'] and b.frame_idx <= query.query_frame]
                selected, selection_proof = select_legacy_target(choices, causal, manifest['video_width'], manifest['video_height'], provenance.task(query.task_id))
                fid = by_original[selected.frame_idx]['sample_id']
                messages = _messages(row, prompt)
                # Native ms-swift ShareGPT input: ordered image placeholders
                # carry only image-independent timestamps/query text.
                user_parts = []
                for part in messages[1]['content']:
                    user_parts.append('<image>' if part['type'] == 'image' else part['text'])
                sft.append({'id': rid, 'messages': [{'role': 'system', 'content': messages[0]['content'][0]['text']},
                    {'role': 'user', 'content': '\n'.join(user_parts)},
                    {'role': 'assistant', 'content': encode({'frame_id': fid})}],
                    'images': [f['path'] for f in manifest['frames']]})
                targets.append({'id': rid, 'task_id':query.task_id,'query_id':query.query_id,'category':category,
                    'query_text':query.query_text,'query_frame':query.query_frame,
                    'frame_id': fid, 'original_frame_idx': selected.frame_idx,
                    'image_path':by_original[selected.frame_idx]['path'],
                    'width':manifest['video_width'],'height':manifest['video_height'],
                    'legal_frame_ids': legal, 'bbox_pixel': list(selected.bbox), 'track_id': selected.track_id,
                    'object_id': selected.gt_object_id, 'occluded': selected.occluded, 'policy': POLICY['version'],
                    'geometry_selection': selection_proof})
                if len(legal) == len(manifest['frames']):
                    excluded.append({'id': rid, 'stage': 'grpo', 'reason': 'all_provided_frames_are_GT'})
                    continue
                native_slot = copy.deepcopy(slot)
                for track in native_slot['tracks']:
                    track['boxes'] = [b for b in track['boxes'] if b['frame_idx'] in by_original]
                native_slot['tracks'] = [t for t in native_slot['tracks'] if t['boxes']]
                native_slot['num_gt_tracks'] = len(native_slot['tracks'])
                answer = {'record_id': rid, 'task_id': query.task_id, 'query_id': query.query_id,
                    'category': slot['category'], 'manifest': {'frames': [{k: f[k] for k in ['sample_id', 'original_frame_idx', 'width', 'height']} for f in manifest['frames']]},
                    'gt_slot': native_slot, 'reward_schema': 'frame_only_GT_set'}
                grpo.append({'record_id': rid, 'prompt': encode(messages), 'images': [f['path'] for f in manifest['frames']], 'answer': encode(answer)})
        products[f'eval/{split}.json'] = positives
        products[f'inference/{split}_all.json'] = all_inputs
        products[f'inference/{split}_positive.json'] = positive_inputs
        stats[split] = {'tasks': len({x[0].task_id for x in entries}), 'queries': len(entries), 'all_category_inputs': len(all_inputs),
            'positive_slots': len(positives), 'reachable_positive_slots': sum(r['gt_slot']['sampling_reachable'] for r in positives)}
    products.update({'frame_sft_train.json': sft, 'grpo_train.jsonl': grpo, 'sft_targets.json': targets,
        'exclusions.json': excluded, 'raw_parse_audit.json': parse_audit,
        'frame_requests.json': [{**r, 'frames': [r['frames'][f] for f in sorted(r['frames'])]} for _, r in sorted(request_map.items())]})
    if provenance is not None:sources.update(provenance.input_hashes)
    for path, expected in {**sources, **code_locks}.items():
        if sha(path) != expected:
            raise ValueError('Source or builder changed while preparing inputs: '+path)
    with staged_directory(output) as stage:
        generated = {}
        for relative, value in products.items():
            path = stage/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text((''.join(encode(row)+'\n' for row in value) if relative.endswith('.jsonl') else encode(value)+'\n'), encoding='utf-8')
            generated[relative] = sha(path)
        result = {'schema_version': 1, 'status': 'PLANNED_NO_PIXELS', 'output': str(output), 'policy': POLICY,
            'parameters': {'splits': splits, 'frame_cap': frame_cap, 'lookback_seconds': lookback_seconds, 'seed': seed,
                'complete_splits': requested_ids is None,
                **({'task_ids': sorted(requested_ids)} if requested_ids is not None else {})},
            'benchmark_root': str(root), 'tasks_path': str(tasks_path), 'videos_root': None if videos_root is None else str(videos_root),
            'source_hashes': dict(sorted(sources.items())), 'code_hashes': code_locks,
            'files': generated, 'counts': {**stats, 'frame_sft_train': len(sft), 'grpo_train': len(grpo),
                'unique_requested_frames': sum(len(r['frames']) for r in request_map.values())},
            'excluded_by_reason': dict(Counter(r['reason'] for r in excluded)),
            'historical_data_used': 'raw_annotation_origin_evidence' if provenance is not None else False,
            'old_canonical_targets_or_augmentation_used':False,'pixels_loaded': False, 'model_calls': 0}
        (stage/'manifest.json').write_text(encode(result)+'\n', encoding='utf-8')
    return result


def verify_build(output):
    output = Path(output).resolve()
    manifest = read(output/'manifest.json')
    if manifest.get('schema_version') != 1 or manifest.get('output') != str(output):
        raise ValueError('Unknown or relocated benchmark build')
    for key in ['source_hashes', 'code_hashes']:
        for path, expected in manifest[key].items():
            if sha(path) != expected:
                raise ValueError(f'Benchmark source changed: {path}')
    if set(manifest['code_hashes']) != {str(p) for p in _code_paths()}:
        raise ValueError('Benchmark code identity differs')
    for relative, expected in manifest['files'].items():
        if sha(_inside(output, relative)) != expected:
            raise ValueError('Generated benchmark input changed: '+relative)
    return manifest


def materialize(output, *, videos_root=None, extractor_factory=None):
    """Explicit local video decode through the released official extractor.

    A failed decode never marks the run complete. Pre-existing PNGs are only
    accepted when their hashes match this build's earlier materialize receipt.
    """
    output = Path(output).resolve()
    manifest = verify_build(output)
    root_arg = videos_root or manifest.get('videos_root')
    if root_arg is None:
        raise ValueError('Explicit local videos_root required')
    videos_root = Path(root_arg).resolve()
    if not videos_root.is_dir():
        raise FileNotFoundError(videos_root)
    receipt_path = output/'materialized.json'
    existing = read(receipt_path) if receipt_path.exists() else {'frames': {}, 'videos': {}}
    if receipt_path.exists() and existing.get('build_manifest_sha256') != sha(output/'manifest.json'):
        raise ValueError('Materialize receipt belongs to a different build')
    requests = read(output/'frame_requests.json')
    for request in requests:
        video = _inside(videos_root, request['video_path'])
        if not video.is_file():
            raise FileNotFoundError(video)
        if request['video_bytes'] is not None and video.stat().st_size != request['video_bytes']:
            raise ValueError(f'Video byte size differs from portable task: {video}')
        identity = {'size': video.stat().st_size, 'mtime_ns': video.stat().st_mtime_ns}
        if str(video) in existing['videos'] and existing['videos'][str(video)] != identity:
            raise ValueError('Source video identity changed')
        existing['videos'][str(video)] = identity
        request['actual_video_path'] = str(video)
        for frame in request['frames']:
            path = Path(frame['path'])
            if not path.is_relative_to(output/'media/frames'):
                raise ValueError('Frame request escapes build media directory')
            if path.exists() and existing['frames'].get(str(path)) != sha(path):
                raise ValueError('Unreceipted or changed cached frame: '+str(path))
    extractor = (extractor_factory or official.FrameExtractor)()
    try:
        for request in requests:
            # Decode is explicit; inspect video header metadata before pixels.
            # The injected factory is a CPU test seam, never an alternate CLI
            # backend. Production always uses the official OpenCV extractor.
            if extractor_factory is None:
                _verify_video_header(extractor.cv2, request)
            try:
                extractor.ensure_frames(request)
            except Exception as exc:
                for frame in request['frames']:
                    if Path(frame['path']).is_file():
                        existing['frames'][frame['path']] = sha(frame['path'])
                existing.update(schema_version=1, status='PARTIAL',
                    build_manifest_sha256=sha(output/'manifest.json'), error=str(exc))
                receipt_path.write_text(encode(existing)+'\n', encoding='utf-8')
                raise
            for frame in request['frames']:
                existing['frames'][frame['path']] = sha(frame['path'])
            existing.update(schema_version=1, status='PARTIAL', build_manifest_sha256=sha(output/'manifest.json'),
                weight_content_hashed=False, video_identity='local size+mtime metadata, not a content hash')
            receipt_path.write_text(encode(existing)+'\n', encoding='utf-8')
    finally:
        extractor.close()
    existing['status'] = 'COMPLETE'
    existing.pop('error', None)
    receipt_path.write_text(encode(existing)+'\n', encoding='utf-8')
    return existing


def _verify_video_header(cv2, request):
    cap = cv2.VideoCapture(request['actual_video_path'])
    try:
        if not cap.isOpened():
            raise RuntimeError('Could not open local source video')
        for prop, expected, name, tolerance in [
            (cv2.CAP_PROP_FRAME_WIDTH, request['video_width'], 'width', .5),
            (cv2.CAP_PROP_FRAME_HEIGHT, request['video_height'], 'height', .5),
            (cv2.CAP_PROP_FRAME_COUNT, request['video_total_frames'], 'frame_count', .5),
            (cv2.CAP_PROP_FPS, request['video_fps'], 'fps', .001),
        ]:
            observed = cap.get(prop)
            if not math.isfinite(observed) or abs(observed-expected) > tolerance:
                raise ValueError(f'Local video {name} disagrees with raw task metadata: {observed} vs {expected}')
    finally:
        cap.release()
