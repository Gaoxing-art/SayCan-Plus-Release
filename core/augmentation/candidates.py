"""Build a new, causal augmentation source pool from raw Train CVAT annotations.

No images, historical SFT choices, nouns, acceptance records or model responses
are read here. Dataset annotations already identify the latest state episode for
each query/object; visibility gaps are not interpreted as state transitions.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from .donor_selection import scene_bucket

SCHEMA_VERSION = 1
POLICY = {
    'version': 'raw-train-causal-largest-rectangle-v1',
    'scope': 'All explicit Train tasks; no Uniform32 or historical SFT filtering',
    'identity': ['task_id', 'query_id', 'object_id', 'category'],
    'episode_rule': 'Annotated query/object/category tracks define the latest state episode; do not split on visibility gaps.',
    'frame_rule': 'Annotated rectangles at or before query frame, within metadata bounds; deleted/outside/invalid boxes excluded.',
    'geometry_rule': 'Four finite, positive-area, fully in-image coordinates; no silent clipping or interpolation.',
    'selection': 'Largest pixel area; ties: latest frame, lexical raw track identity, lexical shape identity, bbox coordinates.',
    'occlusion_rule': 'Occluded annotations retained and recorded; occlusion alone does not change state.',
    'object_name': 'Unset; fresh common image+bbox naming stage required.',
    'scene_rule': 'Explicit scene annotations map to kitchen/non_kitchen; unresolved scenes fail.',
    'historical_data_used': False,
}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _name(value):
    return re.sub(r'[^a-z0-9]', '', str(value).casefold())


def _identity(value):
    if value is None or isinstance(value, bool):
        return ''
    text = str(value).strip()
    if not text:
        return ''
    try:
        number = float(text)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def _integer(value, label):
    if isinstance(value, bool):
        raise ValueError('Boolean is not an integer: ' + label)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError('Invalid integer: ' + label) from None
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError('Invalid integer: ' + label)
    return int(number)


def _within(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Raw input path must be relative and stay inside benchmark root')
    result = (root / p).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Raw input path escapes through a symlink')
    return result


def _schema(value):
    rows = value if isinstance(value, list) else value.get('results')
    if not isinstance(rows, list):
        raise ValueError('labels.json must contain a label list or results list')
    categories, queries, specs = {}, set(), {}
    for label in rows:
        lid = _integer(label['id'], 'label id')
        key = _name(label.get('name', ''))
        if key in {'query', 'queries'}:
            queries.add(lid)
        state = key.removeprefix('object')
        if state in {'ready', 'actionable', 'infeasible'}:
            categories[lid] = state.upper()
        for attr in label.get('attributes') or []:
            aid = _integer(attr['id'], 'attribute specification')
            meaning = _name(attr.get('name', ''))
            if aid in specs and specs[aid] != meaning:
                raise ValueError('Conflicting attribute specification ID')
            specs[aid] = meaning
    if not queries or set(categories.values()) != {'READY', 'ACTIONABLE', 'INFEASIBLE'}:
        raise ValueError('Raw schema must define Query, Ready, Actionable and Infeasible')
    return categories, queries, specs


def _attrs(values, specs):
    result = {}
    for attr in values or []:
        key = specs.get(_integer(attr['spec_id'], 'attribute spec_id'))
        if key:
            value = str(attr.get('value', '')).strip()
            if key in result and result[key] != value:
                raise ValueError('Conflicting repeated attribute: ' + key)
            result[key] = value
    return result


def _scenes(path, train_ids):
    scenes, query_ids = {}, defaultdict(set)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'task_id', 'query_id', 'scene', 'split'} <= set(reader.fieldnames or []):
            raise ValueError('Query scene metadata needs task_id/query_id/scene/split')
        for row in reader:
            tid = _integer(row['task_id'], 'scene task_id')
            if tid not in train_ids:
                continue
            if row['split'].strip().casefold() != 'train':
                raise ValueError('Scene metadata split disagrees with explicit Train task')
            qid, scene = _identity(row['query_id']), row['scene'].strip()
            if not qid or not scene:
                raise ValueError('Train query scene metadata is empty')
            if qid in query_ids[tid]:
                raise ValueError('Duplicate query scene metadata')
            if tid in scenes and scenes[tid] != scene:
                raise ValueError('One Train task has conflicting scene annotations')
            scenes[tid] = scene
            query_ids[tid].add(qid)
    if set(scenes) != train_ids:
        raise ValueError('Scene metadata does not cover every explicit Train task')
    return scenes, query_ids


def build_candidates(benchmark_root, tasks_path, scene_path=None, *, task_ids=None):
    """Return raw Ready/donor candidates plus source hashes and exclusion counts.

    ``benchmark_root`` contains ``annotations/``, ``data_meta/`` and labels.json.
    ``tasks_path`` is the portable task index containing an explicit split.
    Scene metadata defaults to ``queries.csv`` beside the portable task index;
    an absent or inconsistent scene source fails closed.
    Only metadata and annotations of Train tasks are opened. Candidate image
    paths are portable requests, not claims that pixels already exist.
    """
    root = Path(benchmark_root).resolve()
    tasks_path = Path(tasks_path).resolve()
    tasks_value = _read(tasks_path)
    tasks = tasks_value if isinstance(tasks_value, list) else tasks_value.get('results')
    if not isinstance(tasks, list):
        raise ValueError('Portable tasks must contain a list or results list')
    normalized_tasks = []
    seen = set()
    for task in tasks:
        tid = _integer(task.get('task_id', task.get('id')), 'task_id')
        if tid in seen:
            raise ValueError('Duplicate task ID: ' + str(tid))
        seen.add(tid)
        split = str(task.get('split', '')).strip().casefold()
        if split not in {'train', 'val', 'test'}:
            raise ValueError('Task needs explicit Train/Val/Test split: ' + str(tid))
        if split == 'train':
            normalized_tasks.append((tid, task))
    full_train_ids = {tid for tid, _ in normalized_tasks}
    if task_ids is not None:
        selected = set(task_ids)
        if not selected <= seen:
            raise ValueError('Selected augmentation task is missing from the original index')
        normalized_tasks = [(tid, task) for tid, task in normalized_tasks if tid in selected]
    if not normalized_tasks:
        raise ValueError('No explicit Train tasks')
    scene_path = Path(scene_path).resolve() if scene_path is not None else tasks_path.with_name('queries.csv')
    scenes, scene_queries = _scenes(scene_path, {t[0] for t in normalized_tasks})
    labels = _within(root, 'labels.json')
    categories, query_labels, specs = _schema(_read(labels))
    hashes = {'tasks_index': _sha(tasks_path), 'labels.json': _sha(labels), 'query_scene_metadata': _sha(scene_path)}
    exclusions = {}
    pools = []

    def reject(task, reason, *, qid='', oid='', category='', track='', witness=''):
        key = (task, qid, oid, category, track, reason)
        if key not in exclusions:
            exclusions[key] = {'task_id': task, 'query_id': qid, 'object_id': oid,
                               'category': category, 'track_id': track, 'reason': reason,
                               'count': 0, 'example_shape_ids': []}
        row = exclusions[key]
        row['count'] += 1
        if witness and witness not in row['example_shape_ids']:
            row['example_shape_ids'] = sorted([*row['example_shape_ids'], witness])[:5]

    for tid, task in sorted(normalized_tasks):
        annotation_relative = task.get('annotation_path', f'annotations/task_{tid}.json')
        meta_relative = task.get('data_meta_path', f'data_meta/task_{tid}.json')
        annotation_path = _within(root, annotation_relative)
        meta_path = _within(root, meta_relative)
        hashes[str(Path(annotation_relative))] = _sha(annotation_path)
        hashes[str(Path(meta_relative))] = _sha(meta_path)
        meta, annotation = _read(meta_path), _read(annotation_path)
        dimensions = (meta.get('frames') or [{}])[0]
        width = _integer(dimensions.get('width', task.get('width')), 'width')
        height = _integer(dimensions.get('height', task.get('height')), 'height')
        start = _integer(meta.get('start_frame', 0), 'start_frame')
        stop = (_integer(meta['stop_frame'], 'stop_frame') if 'stop_frame' in meta else
                start + _integer(meta.get('size', task.get('frames')), 'size') - 1)
        if width <= 0 or height <= 0 or start < 0 or stop < start:
            raise ValueError('Invalid raw dimensions/frame range for task ' + str(tid))
        if meta.get('frame_filter'):
            raise ValueError('Explicit frame-filter coordinate mapping required for task ' + str(tid))
        for name, observed in [('width', width), ('height', height)]:
            if name in task and _integer(task[name], name) != observed:
                raise ValueError('Portable and raw metadata disagree: ' + name)
        deleted = {_integer(x, 'deleted_frame') for x in meta.get('deleted_frames') or []}
        included = meta.get('included_frames')
        included = None if included is None else {_integer(x, 'included_frame') for x in included}
        query_entries = defaultdict(list)
        declared_queries = set()
        for tag in annotation.get('tags') or []:
            if _integer(tag.get('label_id', -1), 'tag label') not in query_labels:
                continue
            attrs = _attrs(tag.get('attributes'), specs)
            qid = _identity(attrs.get('queryid'))
            if not qid:
                reject(tid, 'missing_query_id')
                continue
            declared_queries.add(qid)
            try:
                frame = _integer(tag.get('frame'), 'query frame')
            except ValueError:
                reject(tid, 'invalid_query_frame', qid=qid)
                continue
            query_entries[qid].append((frame, attrs.get('querytext', '')))
        if declared_queries != scene_queries[tid]:
            raise ValueError('Raw query identities and scene metadata differ for Train task ' + str(tid))
        queries = {}
        for qid, entries in sorted(query_entries.items()):
            frames = {e[0] for e in entries}
            texts = {e[1] for e in entries if e[1]}
            if len(frames) != 1 or len(texts) != 1:
                reject(tid, 'ambiguous_query_tag', qid=qid)
                continue
            frame, text = next(iter(frames)), next(iter(texts))
            if not start <= frame <= stop:
                reject(tid, 'query_frame_out_of_bounds', qid=qid)
                continue
            queries[qid] = (frame, text)
        grouped = defaultdict(list)

        def consume(shape, category, track, inherited):
            overrides = _attrs(shape.get('attributes'), specs)
            attrs = {**inherited, **overrides}
            reset = []
            changed_identity = any(_identity(inherited.get(key)) and
                                   _identity(attrs.get(key)) != _identity(inherited.get(key))
                                   for key in ['queryid', 'objectid'])
            if changed_identity:
                # Query-specific availability explanations cannot migrate to a
                # different query/object merely because a track has base attrs.
                for key in ['reason', 'hopnum', 'category', 'querytext']:
                    if key not in overrides and key in inherited:
                        attrs.pop(key, None)
                        reset.append(key)
            qid, oid = _identity(attrs.get('queryid')), _identity(attrs.get('objectid'))
            sid = _identity(shape.get('id')) or 'anonymous-' + hashlib.sha256(_canonical(shape).encode()).hexdigest()[:20]
            details = dict(qid=qid, oid=oid, category=category, track=track, witness=sid)
            if not qid or not oid:
                reject(tid, 'missing_object_or_query_identity', **details)
                return
            if qid not in queries:
                reject(tid, 'missing_or_invalid_query', **details)
                return
            if shape.get('outside', False):
                reject(tid, 'outside', **details)
                return
            try:
                frame = _integer(shape.get('frame'), 'shape frame')
            except ValueError:
                reject(tid, 'invalid_frame', **details)
                return
            if not start <= frame <= stop or frame in deleted or included is not None and frame not in included:
                reject(tid, 'unavailable_frame', **details)
                return
            if frame > queries[qid][0]:
                reject(tid, 'after_query', **details)
                return
            points = shape.get('points')
            if shape.get('type', 'rectangle') != 'rectangle' or not isinstance(points, list) or len(points) != 4:
                reject(tid, 'invalid_rectangle', **details)
                return
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in points):
                reject(tid, 'invalid_coordinates', **details)
                return
            x1, y1, x2, y2 = map(float, points)
            if not x1 < x2 or not y1 < y2:
                reject(tid, 'nonpositive_area', **details)
                return
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                reject(tid, 'bbox_out_of_image', **details)
                return
            grouped[(qid, oid, category)].append(dict(
                frame=frame, box=[x1, y1, x2, y2], area=(x2-x1)*(y2-y1),
                track=track, shape=sid, attrs=attrs, occluded=bool(shape.get('occluded', False)),
                discarded_inherited_query_attributes=sorted(reset)))

        for track in annotation.get('tracks') or []:
            category = categories.get(_integer(track.get('label_id', -1), 'track label'))
            if not category:
                continue
            track_id = _identity(track.get('id')) or 'anonymous-track-' + hashlib.sha256(_canonical(track).encode()).hexdigest()[:20]
            inherited = _attrs(track.get('attributes'), specs)
            for shape in track.get('shapes') or []:
                consume(shape, category, track_id, inherited)
        for shape in annotation.get('shapes') or []:
            category = categories.get(_integer(shape.get('label_id', -1), 'shape label'))
            if not category:
                continue
            attrs = _attrs(shape.get('attributes'), specs)
            sid = 'standalone:' + ':'.join([category, _identity(attrs.get('queryid')), _identity(attrs.get('objectid'))])
            consume(shape, category, sid, {})
        for (qid, oid, category), choices in sorted(grouped.items()):
            selected = min(choices, key=lambda r: (-r['area'], -r['frame'], r['track'], r['shape'], tuple(r['box'])))
            frame, box = selected['frame'], selected['box']
            key = [tid, qid, oid, category]
            attrs = selected['attrs']
            row = dict(
                id='raw_' + hashlib.sha256(_canonical(key).encode()).hexdigest()[:24],
                task_id=tid, query_id=qid, object_id=oid,
                track_ids=sorted({r['track'] for r in choices}), category=category,
                query_text=queries[qid][1], query_frame=queries[qid][0], frame_index=frame,
                width=width, height=height, bbox_pixel=box,
                bbox_norm1000=[1000*x/(width if i % 2 == 0 else height) for i, x in enumerate(box)],
                source_reason=attrs.get('reason', ''), source_hop_num=attrs.get('hopnum', ''),
                source_infeasible_category=attrs.get('category', ''),
                scene=scenes[tid], scene_bucket=scene_bucket(scenes[tid]),
                image_path=f'media/frames/task_{tid}/frame_{frame:08d}.png',
                object_name=None, split='train', occluded=selected['occluded'],
                provenance=dict(annotation_path=str(Path(annotation_relative)),
                                annotation_sha256=hashes[str(Path(annotation_relative))],
                                data_meta_path=str(Path(meta_relative)),
                                selected_track_id=selected['track'], selected_shape_id=selected['shape'],
                                valid_annotated_box_count=len(choices),
                                source_reason_variants=sorted({r['attrs'].get('reason', '') for r in choices}),
                                discarded_inherited_query_attributes=selected['discarded_inherited_query_attributes'],
                                selection_policy=POLICY['version'], pixels_loaded=False,
                                episode_semantics='Dataset latest-state annotation contract; no gap-based state inference.'))
            pools.append(row)
    from .donor_sources import rebuild_donors
    donors,donor_excluded,donor_hashes=rebuild_donors(root,normalized_tasks,scenes,full_train_ids=full_train_ids)
    hashes.update(donor_hashes)
    policy=dict(POLICY,donor_identity=['task_id','query_id','category','object_id','logical_track_id'],
        donor_selection='Original object_naming.py representative; current raw per-track canonical reconstructed, otherwise original full-track quality ranking',
        donor_uniform32_reachability_filter=False,donor_query_frame_cutoff=False)
    if task_ids is not None:
        policy.update(scope='Train tasks from the verified benchmark subset',
                      train_task_ids=sorted(tid for tid, _ in normalized_tasks))
    return dict(schema_version=SCHEMA_VERSION, policy=policy, input_hashes=dict(sorted(hashes.items())),
                ready=[r for r in pools if r['category'] == 'READY'],donors=donors,
                excluded=[exclusions[k] for k in sorted(exclusions) if not exclusions[k]['category'] or exclusions[k]['category']=='READY']+donor_excluded)
