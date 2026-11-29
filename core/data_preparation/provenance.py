"""Portable raw annotation-source history, independent of chosen SFT targets.

Historical annotation anchors and SAM trajectories are scientific benchmark
provenance. They are not accepted augmentation images, teacher nouns or a
canonical-FID lookup table. Missing history is never guessed to mean human.
"""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path

BATCHES = ('sam31_full', 'sam31_completed_forward_rerun_20260914',
    'sam31_corrected_delta_20260915', 'sam31_benchmark_final_20260920')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')


def _no_targets(value):
    forbidden = {'selected_frame','selected_frame_id','canonical_frame','previous_canonical_frame',
        'selected_bbox','sampled_frames','sampled_gt_frame_count','chosen_frame','accepted_images'}
    if isinstance(value,dict):
        if set(value)&forbidden:
            raise ValueError('Annotation provenance cannot be a preselected training-target table')
        for item in value.values():_no_targets(item)
    elif isinstance(value,list):
        for item in value:_no_targets(item)


def write_portable_provenance(transport_path, output):
    """Split a strictly collected raw-source transport into public task JSONs.

    The collector exports raw algorithm fields only, plus source-file hashes,
    completeness and project-confirmed full-human annotation declarations.
    No canonical target CSV is accepted by this conversion.
    """
    transport_path,output=Path(transport_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    with gzip.open(transport_path,'rt',encoding='utf-8') as stream:payload=json.load(stream)
    if (payload.get('schema_version')!=1 or payload.get('kind')!='raw_annotation_provenance'
            or payload.get('status')!='COMPLETE'):
        raise ValueError('Incomplete raw annotation provenance collection')
    _no_targets(payload)
    inventories=payload['batch_inventory']
    if ([x['name'] for x in inventories]!=list(BATCHES)
            or any(not x['all_metadata_files'] or not x['all_tracked_files'] for x in inventories)):
        raise ValueError('All four original historical batch scopes are required')
    tasks=payload.pop('task_records')
    if sorted(t['task_id'] for t in tasks)!=sorted(payload['task_ids']):
        raise ValueError('Collected task identities differ')
    output.mkdir(parents=True)
    index=[]
    for task in tasks:
        path=output/f"task_{task['task_id']}.json"
        _write(path,task)
        index.append({'task_id':task['task_id'],'path':path.name,'sha256':_sha(path),'bytes':path.stat().st_size})
    payload.update(tasks=index,transport_sha256=_sha(transport_path),
        input_semantics='Raw annotation anchors/trajectories and origin declarations; no canonical targets or augmentation acceptance')
    _write(output/'manifest.json',payload)
    return output/'manifest.json'


class AnnotationProvenance:
    def __init__(self, root, train_ids):
        self.root=Path(root).resolve()
        self.manifest=_read(self.root/'manifest.json')
        value=self.manifest
        if (value.get('schema_version')!=1 or value.get('kind')!='raw_annotation_provenance'
                or value.get('status')!='COMPLETE'):
            raise ValueError('Complete original annotation provenance is required for trusted selection')
        _no_targets(value)
        self.index={int(x['task_id']):x for x in value['tasks']}
        if len(self.index)!=len(value['tasks']) or set(self.index)!=set(train_ids):
            raise ValueError('Annotation provenance must cover exactly the explicit Train tasks')
        if [x['name'] for x in value['batch_inventory']]!=list(BATCHES):
            raise ValueError('Annotation provenance lacks the complete four-batch scope')
        self.input_hashes={str(self.root/'manifest.json'):_sha(self.root/'manifest.json')}
        self.cache={}

    def task(self, tid):
        if tid in self.cache:return self.cache[tid]
        item=self.index[tid]
        rel=Path(item['path'])
        path=(self.root/rel).resolve()
        if rel.is_absolute() or '..' in rel.parts or not path.is_relative_to(self.root):
            raise ValueError('Annotation provenance task path escapes its root')
        observed=_sha(path)
        if observed!=item['sha256']:raise ValueError('Raw annotation provenance task changed')
        task=_read(path)
        _no_targets(task)
        if (task.get('schema_version')!=1 or task.get('task_id')!=tid
                or task.get('construction_group') not in {'legacy_human','generated_nonkitchen'}
                or [b['name'] for b in task['batches']]!=list(BATCHES)
                or [b['priority'] for b in task['batches']]!=list(range(4))):
            raise ValueError('Invalid annotation provenance task identity/batches')
        for d in task['human_full_tracks']:
            if (int(d['task_id'])!=tid or d['revised_track_provenance']!='human_full_track_without_sam31'):
                raise ValueError('Invalid full-human annotation origin declaration')
        self.input_hashes[str(path)]=observed
        self.cache[tid]=task
        return task
