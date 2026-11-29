"""Construct labels from fresh accepted images without historical Ready pair IDs."""
import copy
import json
import math
from pathlib import Path

from .protocol import REPO, identity, read, sha


def _box(box):
    if (not isinstance(box, list) or len(box) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1000 for x in box)
            or not box[0] < box[2] or not box[1] < box[3]):
        raise ValueError('Valid current normalized bbox required')
    return box


def templates():
    systems = read(REPO / 'data/prompts/systems.json')
    found = {}
    for category in ['READY', 'ACTIONABLE', 'INFEASIBLE']:
        marker = 'Return only the requested category: ' + category + '.'
        for system in systems.values():
            if marker not in system or 'using a single egocentric image' not in system:
                continue
            kind = 'naming' if 'Return only the object type as a short English noun phrase.' in system else 'grounding'
            if kind == 'grounding' and '"bbox"' not in system:
                continue
            if (category, kind) in found and found[category, kind] != system:
                raise ValueError('Conflicting image prompt templates')
            found[category, kind] = system
    if len(found) != 6:
        raise ValueError('All current image naming/grounding templates required')
    return found


def _records(prompts, state, name, box, query, image):
    _box(box)
    if not isinstance(name, str) or not name.strip() or not isinstance(query, str) or not query.strip():
        raise ValueError('Current object name and intention required')
    records = []
    for kind in ['naming', 'grounding']:
        answer = name if kind == 'naming' else json.dumps({'prediction': {'bbox': box}}, separators=(',', ':'))
        user = '[Single egocentric image]\n<image>\n\nUser intention: ' + query + '\n'
        if kind == 'grounding':
            user += ('\nThe target object type identified in the preceding reasoning step is: ' + name + '.\n\n'
                     'Where can I locate ' + name + ' in the image?\n\n'
                     'Ground this object type according to the original intention and requested target category.\n\n'
                     'Return only the original prediction JSON.')
        records.append(dict(messages=[dict(role='system', content=prompts[state, kind]),
            dict(role='user', content=user), dict(role='assistant', content=answer)], images=[str(Path(image).resolve())]))
    return records


def original_records(named):
    """Build the real-image SFT base from this run's raw GT and new Qwen nouns."""
    prompts = templates()
    rows, seen = [], set()
    for item in named:
        if item['id'] in seen or item['split'] != 'train' or item['category'] not in {'READY', 'ACTIONABLE', 'INFEASIBLE'}:
            raise ValueError('Distinct original Train objects required')
        seen.add(item['id'])
        if sha(item['image_path']) != item['image_sha256']:
            raise ValueError('Current original image changed')
        rows.extend(_records(prompts, item['category'], item['object_name'], item['bbox_norm1000'],
                             item['query_text'], item['image_path']))
    return rows


def _slot(row):
    task, query, category = row['task_id'], str(row['query_id']), row['category']
    if type(task) is not int or not query or category not in {'READY', 'ACTIONABLE', 'INFEASIBLE'}:
        raise ValueError('Current task/query/category slot required')
    return task, query, category


def _base_binding(item, pair):
    fields = ['task_id', 'query_id', 'category', 'object_id', 'object_name', 'frame_index',
              'bbox_norm1000', 'query_text', 'image_path', 'image_sha256']
    return dict({key: copy.deepcopy(item[key]) for key in fields}, pair_sha256=identity(pair))


def canonical_original_records(named, benchmark_build, *, naming_manifest=None):
    """Use this build's shared SFT representative frame/box and this run's new noun."""
    from core.data_preparation.benchmark import verify_build
    root = Path(benchmark_build).resolve()
    raw_manifest = verify_build(root)
    decoded = read(root / 'materialized.json')
    if decoded.get('status') != 'COMPLETE' or decoded.get('build_manifest_sha256') != sha(root / 'manifest.json'):
        raise ValueError('Canonical SFT images require this build complete decode receipt')
    def key(row):
        return (int(row['task_id']), str(row['query_id']), str(row['category']).upper(), str(row['object_id']))
    if naming_manifest is not None:
        naming_root = Path(naming_manifest['benchmark_root'])
        pairs = [(naming_root / 'labels.json', Path(raw_manifest['benchmark_root']) / 'labels.json'),
                 (Path(naming_manifest['tasks_path']), Path(raw_manifest['tasks_path']))]
        pairs += [(naming_root / row['provenance']['data_meta_path'],
                   Path(raw_manifest['benchmark_root']) / row['provenance']['data_meta_path']) for row in named]
        for left, right in pairs:
            if (naming_manifest['inputs'].get(str(left.resolve())) is None
                    or naming_manifest['inputs'][str(left.resolve())] != raw_manifest['source_hashes'].get(str(right.resolve()))):
                raise ValueError('Naming and canonical SFT metadata/schema/split differ')
    grouped_names = {}
    for source in named:
        if source['split'] != 'train':
            raise ValueError('Current Train naming identities required')
        origin = source.get('provenance', {})
        relative = Path(origin.get('annotation_path', ''))
        if (not origin.get('annotation_sha256') or relative.is_absolute() or '..' in relative.parts
                or raw_manifest['source_hashes'].get(str((Path(raw_manifest['benchmark_root']) / relative).resolve()))
                    != origin['annotation_sha256']):
            raise ValueError('Naming and canonical SFT build use different original annotations')
        grouped_names.setdefault(key(source), []).append(source)
    names = {}
    for object_key, sources in grouped_names.items():
        bytrack, claimed = {}, set()
        for source in sources:
            tracks = source.get('track_ids')
            chosen = source.get('provenance', {}).get('selected_track_id')
            if tracks is not None and (not isinstance(tracks, list) or not tracks
                    or any(type(track) not in (int, str) or not str(track).strip() for track in tracks)):
                raise ValueError('Explicit naming track identities required')
            declared = [str(track) for track in tracks] if tracks is not None else []
            if len(declared) != len(set(declared)):
                raise ValueError('Repeated naming track identity')
            if chosen is not None:
                if type(chosen) not in (int, str) or not str(chosen).strip():
                    raise ValueError('Invalid selected naming track')
                chosen = str(chosen)
                if declared and chosen not in declared:
                    raise ValueError('Selected naming track is outside its declaration')
            elif len(declared) == 1:
                chosen = declared[0]
            elif declared or len(sources) != 1 or naming_manifest is not None:
                raise ValueError('Ambiguous or missing selected naming track')
            scope = set(declared or ([chosen] if chosen is not None else []))
            if claimed & scope or chosen in bytrack:
                raise ValueError('Overlapping or duplicated naming track identities')
            claimed.update(scope)
            bytrack[chosen] = source
        names[object_key] = bytrack
    selected, exclusions, seen = [], [], set()
    for target in read(root / 'sft_targets.json'):
        if target['id'] in seen:
            raise ValueError('Duplicate canonical SFT slot')
        seen.add(target['id'])
        bytrack = names.get(key(target))
        if bytrack is None:
            exclusions.append(dict(record_id=target['id'], reason='no_valid_current_Qwen_name_for_selected_object'))
            continue
        target_track = str(target['track_id'])
        source = bytrack.get(target_track)
        # Only legacy single-source unit fixtures may omit track metadata.
        if source is None and set(bytrack) == {None}:
            source = bytrack[None]
        if source is None:
            exclusions.append(dict(record_id=target['id'], reason='no_valid_current_Qwen_name_for_selected_track',
                                   selected_track_id=target_track, available_track_ids=sorted(bytrack)))
            continue
        if source['query_text'] != target['query_text']:
            raise ValueError('Canonical naming intention differs from this raw query')
        image = Path(target['image_path'])
        image_sha = sha(image)
        if decoded['frames'].get(str(image)) != image_sha:
            raise ValueError('Canonical SFT image changed since decode')
        from PIL import Image
        with Image.open(image) as loaded:
            if loaded.size != (target['width'], target['height']):
                raise ValueError('Canonical SFT image dimensions differ')
        box = [round(float(value) / (target['width'] if index % 2 == 0 else target['height']) * 1000, 6)
               for index, value in enumerate(target['bbox_pixel'])]
        _box(box)
        selected.append(dict(source, id='canonical_' + target['id'],
            category=target['category'], object_name=source['object_name'], query_text=target['query_text'],
            image_path=str(image), image_sha256=image_sha, bbox_norm1000=box,
            width=target['width'], height=target['height'], frame_index=target['original_frame_idx'],
            canonical_track_id=target_track))
    rows = original_records(selected)
    bindings = [dict(_base_binding(item, rows[2 * i:2 * i + 2]),
                     selected_track_id=item['canonical_track_id']) for i, item in enumerate(selected)]
    return rows, dict(canonical_targets=len(seen), exported_sources=len(selected), exclusions=exclusions,
        base_slots=bindings,
        shared_Image_and_Frame_SFT_representatives=True, name_source='this_run_Qwen27B',
        canonical_build_manifest_sha256=sha(root / 'manifest.json'),
        canonical_targets_sha256=sha(root / 'sft_targets.json'), historical_target_table_used=False)


def build(accepted, *, base_records=None, base_slots=None, order='manifest'):
    """Apply the original paired-label replacement recipe using current raw IDs."""
    prompts = templates()
    if order not in {'manifest', 'case_id'}:
        raise ValueError('Unknown scene order')
    if base_records is None and base_slots is not None:
        raise ValueError('Base slot bindings need their naming/grounding records')
    pairs, bindings = {}, {}
    if base_records is not None:
        if (not isinstance(base_slots, list) or len(base_records) % 2
                or len(base_slots) * 2 != len(base_records)):
            raise ValueError('Bound naming/grounding pairs required')
        for index, source in enumerate(base_slots):
            slot = _slot(source)
            pair = base_records[2 * index:2 * index + 2]
            expected = _records(prompts, source['category'], source['object_name'], source['bbox_norm1000'],
                                source['query_text'], source['image_path'])
            if (slot in pairs or pair != expected or identity(pair) != source['pair_sha256']
                    or sha(source['image_path']) != source['image_sha256']):
                raise ValueError('Canonical base pair identity, order or media changed')
            pairs[slot], bindings[slot] = pair, source
    selected = list(accepted)
    if order == 'case_id':
        selected.sort(key=lambda row: row['case_id'])
    seen, synthetic_ids, removed, new_rows = set(), set(), set(), []
    for case in selected:
        if case.get('status') != 'KEEP':
            raise ValueError('Only completed fresh KEEP cases are accepted')
        case_id = case['case_id']
        if (case_id in seen or case['synthetic_id'] in synthetic_ids
                or not case['synthetic_id'].startswith('fresh_')):
            raise ValueError('Duplicate or historical case identity')
        seen.add(case_id)
        synthetic_ids.add(case['synthetic_id'])
        ready = case['original_ready']
        if ready['split'] != 'train' or ready['category'] != 'READY':
            raise ValueError('Fresh original Train Ready source required')
        slot = _slot(ready)
        if (case['object_name'] != ready['object_name'] or case['query_text'] != ready['query_text']
                or sha(ready['image_path']) != ready['image_sha256']):
            raise ValueError('Matched Ready noun, intention or current image changed')
        _box(ready['bbox_norm1000'])
        image = Path(case['final_image_path'])
        if not image.is_file() or sha(image) != case['final_image_sha256']:
            raise ValueError('Accepted current image missing or changed')
        if case['visual_review']['decision'] != 'ACCEPT' or not case['generation']['program_pass']:
            raise ValueError('Image did not pass program and visual review')
        category = case['category']
        if category not in {'ACTIONABLE', 'INFEASIBLE'}:
            raise ValueError('Invalid inserted state')
        donor = case.get('donor')
        if donor is not None and (donor['split'] != 'train' or donor['category'] != category
                                  or donor['object_name'] != case['object_name']):
            raise ValueError('Matched donor state or noun changed')
        box = _box(case['actual_bbox_norm1000'])
        if base_records is not None:
            source = bindings.get(slot)
            if source is None:
                raise ValueError('Accepted Ready slot has no canonical base pair')
            if any(ready[key] != source[key] for key in
                   ['object_id', 'object_name', 'frame_index', 'bbox_norm1000', 'query_text']):
                raise ValueError('Accepted Ready differs from its canonical object/frame/box/intention')
            from PIL import Image
            with Image.open(ready['image_path']) as actual, Image.open(source['image_path']) as original:
                if actual.size != original.size or actual.convert('RGB').tobytes() != original.convert('RGB').tobytes():
                    raise ValueError('Accepted Ready pixels differ from the canonical base view')
            rn, rg = copy.deepcopy(pairs[slot])
            sn, sg = copy.deepcopy(pairs[slot])
            marker = 'Return only the requested category: READY.'
            for record in [sn, sg]:
                if record['messages'][0]['content'].count(marker) != 1:
                    raise ValueError('Unknown category prompt template')
                record['messages'][0]['content'] = record['messages'][0]['content'].replace(
                    marker, 'Return only the requested category: ' + category + '.')
            sg['messages'][-1]['content'] = json.dumps({'prediction': {'bbox': box}}, separators=(',', ':'))
            for record in [rn, rg, sn, sg]:
                record['images'] = [str(image.resolve())]
            new_rows.extend([rn, rg, sn, sg])
            removed.add(slot)
        else:
            new_rows.extend(_records(prompts, 'READY', ready['object_name'], ready['bbox_norm1000'],
                                     ready['query_text'], image))
            new_rows.extend(_records(prompts, category, case['object_name'], box, case['query_text'], image))
    rows = [copy.deepcopy(record) for slot, pair in pairs.items() if slot not in removed for record in pair]
    rows.extend(new_rows)
    expected_count = len(base_records or []) - 2 * len(removed) + 4 * len(selected)
    if len(rows) != expected_count:
        raise AssertionError('Paired label budget mismatch')
    audit = dict(accepted_scenes=len(selected), original_records=len(base_records or []), real_records=len(base_records or []),
                 new_scene_records=4 * len(selected), records=len(rows),
                 original_ready_pairs_removed=len(removed), removed_original_READY_slots=len(removed),
                 removed_original_records=2 * len(removed), each_new_scene_records=4, scene_order=order,
                 merge_policy='replace each accepted original READY pair once; add four records per new scene',
                 historical_SFT_pair_IDs_used=False, name_source='this_run_Qwen27B', dataset_semantic_sha256=identity(rows))
    return rows, audit
