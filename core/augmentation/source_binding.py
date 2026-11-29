"""Bind augmentation READY scenes to this run's raw-rebuilt SFT representative.

This reads the current verified benchmark build, not a published canonical
lookup or a historical image/name/acceptance table. Donors remain independent
raw Train object/state sources.
"""
from __future__ import annotations
import copy
from pathlib import Path

from core.data_preparation.benchmark import POLICY, verify_build
from .protocol import identity, read, sha


def verified_source(benchmark_build, benchmark_root, tasks_path, task_ids=None):
    build=Path(benchmark_build).resolve()
    manifest=verify_build(build)
    benchmark_root,tasks_path=Path(benchmark_root).resolve(),Path(tasks_path).resolve()
    if (Path(manifest['benchmark_root']).resolve()!=benchmark_root
            or Path(manifest['tasks_path']).resolve()!=tasks_path
            or manifest['parameters']['frame_cap']!=32
            or manifest['parameters']['lookback_seconds']!=135.0
            or 'train' not in manifest['parameters']['splits']
            or manifest['policy']['version'] != POLICY['version']):
        raise ValueError('Augmentation requires the full current raw benchmark paper-selector build with matching inputs/splits')
    parameters = manifest['parameters']
    if task_ids is None:
        if parameters.get('complete_splits') is not True:
            raise ValueError('Subset augmentation requires the exact --task-ids of the verified benchmark build')
    elif (not task_ids or any(type(t) is not int or t <= 0 for t in task_ids)
          or len(set(task_ids)) != len(task_ids) or parameters.get('complete_splits') is not False
          or parameters.get('task_ids') != sorted(task_ids)):
        raise ValueError('Augmentation task IDs must match the verified subset build exactly')
    return manifest


def canonical_ready(pool, benchmark_build, manifest):
    build=Path(benchmark_build).resolve()
    targets=read(build/'sft_targets.json')
    raw={(r['task_id'],str(r['query_id']),r['object_id']):r for r in pool['ready']}
    ready=[];seen=set()
    for selected in targets:
        if selected['category']!='READY':continue
        key=(selected['task_id'],str(selected['query_id']),str(selected['object_id']))
        if key not in raw or selected['id'] in seen:
            raise ValueError('Current canonical READY object is absent/duplicated in raw Train candidates')
        seen.add(selected['id'])
        original=raw[key]
        if (original['query_text']!=selected['query_text'] or original['query_frame']!=selected['query_frame']
                or original['width']!=selected['width'] or original['height']!=selected['height']):
            raise ValueError('Canonical and raw READY query/metadata disagree')
        expected_frame=(build/f"media/frames/task_{key[0]}/frame_{selected['original_frame_idx']:08d}.png").resolve()
        if Path(selected['image_path']).resolve()!=expected_frame:
            raise ValueError('Canonical READY frame escapes the current benchmark build')
        provenance={k:original['provenance'][k] for k in ['annotation_path','annotation_sha256','data_meta_path']}
        provenance.update(raw_object_candidate_id=original['id'],selected_track_id=selected['track_id'],
            selected_shape_id=None, selection_policy=manifest['policy']['version'],
            benchmark_manifest_sha256=sha(build/'manifest.json'),canonical_targets_sha256=sha(build/'sft_targets.json'),
            selected_record_sha256=identity(selected),selected_geometry_and_origin=selected['geometry_selection'],
            pixels_loaded=False,episode_semantics='Current raw latest-state annotation episode; no gap-based inference')
        box=list(selected['bbox_pixel'])
        row=copy.deepcopy(original)
        row.update(id=selected['id'],query_id=str(selected['query_id']),track_id=selected['track_id'],track_ids=[selected['track_id']],frame_index=selected['original_frame_idx'],
            bbox_pixel=box,bbox_norm1000=[round(float(value)/(selected['width'] if i%2==0 else selected['height'])*1000,6) for i,value in enumerate(box)],
            image_path=f"media/frames/task_{key[0]}/frame_{selected['original_frame_idx']:08d}.png",
            object_name=None,occluded=selected['occluded'],source_reason='',source_hop_num='',source_infeasible_category='',
            provenance=provenance)
        ready.append(row)
    if not ready:raise ValueError('Current raw benchmark build has no canonical READY scenes')
    result=copy.deepcopy(pool)
    result['ready']=ready
    result['policy'].update(ready_selection='Current full raw paper-selector READY frame/object/box shared with original SFT pair',
        old_accepted_augmentation_or_name_used=False)
    reference={'path':str(build),'manifest_sha256':sha(build/'manifest.json'),
        'targets_sha256':sha(build/'sft_targets.json'),'canonical_ready':len(ready)}
    if 'task_ids' in manifest['parameters']:
        reference['task_ids'] = manifest['parameters']['task_ids']
        reference['train_task_ids'] = result['policy']['train_task_ids']
    return result,reference
