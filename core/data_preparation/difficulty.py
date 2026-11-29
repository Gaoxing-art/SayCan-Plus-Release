"""Fresh SFT2 → Train-only measured difficulty → query-complete GRPO subset.

The measured-extreme filter uses predictions from the current Frame-SFT
adapter. Selection retains complete queries. No model is loaded by this module.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from core.preparation import staged_directory
from pathlib import Path
import subprocess
import sys
import uuid

from .benchmark import REPO, encode, read, sha, verify_build
from core.inference.frame_contract import parse_frame


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(encode(value)+'\n', encoding='utf-8')


def _lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _runtime():
    return [REPO/'core/preparation.py', Path(__file__).resolve(), Path(__file__).with_name('profile_worker.py'),
        REPO/'core/inference/frame_contract.py', REPO/'tools/profile_grpo_pool.py']


def _check_stage(adapter, model, source_sha):
    proof = read(adapter/'SAYCAN_STAGE.json')
    adapter_sha = sha(adapter/'adapter_model.safetensors')
    if (proof.get('stage') != 'frame_sft2' or proof.get('native_assistant_CE') is not True
            or proof.get('completed') is not True or proof.get('adapter_sha256') != adapter_sha
            or type(proof.get('step')) is not int or type(proof.get('expected_updates')) is not int
            or proof['expected_updates'] < 1 or proof['step'] != proof['expected_updates']
            or proof.get('source_sha256') != source_sha
            or proof.get('base_model_config_sha256') != sha(model/'config.json')):
        raise ValueError('Profiling requires this raw build\'s completed fresh Frame SFT2 checkpoint/backbone')
    if read(model/'config.json').get('model_type') != 'qwen3_vl':
        raise ValueError('Difficulty profiling uses the Qwen3-VL SFT2 backbone, separate from Qwen27B naming')
    return proof, adapter_sha


def prepare_profile(build, frame_adapter, base_model, output, *, scene_path=None,
                    seed=0, batch_size=4,
                    max_new_tokens=1536, thinking_token_budget=1024):
    build, frame_adapter, base_model, output = (Path(p).resolve() for p in [build, frame_adapter, base_model, output])
    if output.exists():
        raise FileExistsError(output)
    manifest = verify_build(build)
    if type(seed) is not int or seed < 0 or type(batch_size) is not int or batch_size < 4:
        raise ValueError('Nonnegative seed and profiling batch_size at least 4 required')
    if type(max_new_tokens) is not int or type(thinking_token_budget) is not int or not 0 < thinking_token_budget < max_new_tokens:
        raise ValueError('Valid thinking budget below max_new_tokens required')
    pool = build/'grpo_train.jsonl'
    source = _lines(pool)
    if not source:
        raise ValueError('No structural GRPO candidates in this build')
    _, adapter_sha = _check_stage(frame_adapter, base_model, sha(build/'frame_sft_train.json'))
    material = read(build/'materialized.json')
    if material.get('status') != 'COMPLETE' or material.get('build_manifest_sha256') != sha(build/'manifest.json'):
        raise ValueError('Materialize this raw benchmark build before difficulty profiling')
    tasks = read(manifest['tasks_path'])
    tasks = tasks if isinstance(tasks, list) else tasks['results']
    train_ids = {int(t.get('task_id',t.get('id'))) for t in tasks if str(t.get('split','')).strip().casefold()=='train'}
    scene_path = Path(scene_path).resolve() if scene_path is not None else Path(manifest['tasks_path']).with_name('queries.csv')
    scenes = {}
    with scene_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'task_id','query_id','scene','split'} <= set(reader.fieldnames or []):
            raise ValueError('Scene metadata needs task_id/query_id/scene/split')
        for row in reader:
            if int(row['task_id']) not in train_ids:
                continue
            key = (int(row['task_id']), row['query_id'].strip())
            scene = row['scene'].strip().casefold()
            if row['split'].strip().casefold() != 'train' or not scene or key in scenes:
                raise ValueError('Invalid or duplicate Train scene metadata')
            scenes[key] = scene
    positive_ids = defaultdict(set)
    for row in read(build/'eval/train.json'):
        positive_ids[(row['task_id'], row['query_id'])].add(row['record_id'])
    grouped = defaultdict(list)
    for row in source:
        bundle = json.loads(row['answer'])
        key = (bundle['task_id'], str(bundle['query_id']))
        if key[0] not in train_ids or row['record_id'] != bundle['record_id']:
            raise ValueError('Non-Train or inconsistent structural candidate')
        grouped[key].append(row)
    queries, inputs, exclusions, media = [], [], [], {}
    for key in sorted(positive_ids):
        rows = grouped.get(key, [])
        ids = {r['record_id'] for r in rows}
        if ids != positive_ids[key]:
            exclusions.append({'task_id':key[0], 'query_id':key[1], 'reason':'incomplete_positive_query_due_to_unreachable_or_allGT',
                'positive_ids': sorted(positive_ids[key]), 'candidate_ids':sorted(ids)})
            continue
        if key not in scenes:
            raise ValueError('Missing scene for current Train query')
        slots = []
        for row in rows:
            bundle = json.loads(row['answer'])
            messages = json.loads(row['prompt'])
            image_order = [part['image'] for message in messages for part in message['content'] if part.get('type')=='image']
            if (len(bundle['manifest']['frames']) != len(row['images'])
                    or image_order != row['images'] or [m['role'] for m in messages] != ['system','user']):
                raise ValueError('Candidate prompt/image/manifest order mismatch')
            frames = [{**frame, 'path': path} for frame,path in zip(bundle['manifest']['frames'], row['images'])]
            if len(frames) != len(row['images']) or not frames:
                raise ValueError('Candidate image/manifest mismatch')
            for image in row['images']:
                observed = sha(image)
                if material['frames'].get(image) != observed:
                    raise ValueError('Profiling image differs from this build\'s decode receipt')
                media[image] = observed
            gt = {b['frame_idx'] for t in bundle['gt_slot']['tracks'] for b in t['boxes']}
            legal = [f['sample_id'] for f in frames if f['original_frame_idx'] in gt]
            if not legal or len(legal) == len(frames):
                raise ValueError('Unexpected unreachable/all-GT structural candidate')
            slots.append({'record_id':row['record_id'], 'category':bundle['category'].upper(), 'GT_frame_ids':legal})
            inputs.append({'record_id':row['record_id'], 'task_id':key[0], 'query_id':key[1],
                'category':bundle['category'], 'source_row_sha256':digest(row), 'messages':json.loads(row['prompt']),
                'images':row['images'], 'frames':frames})
        sets = [set(s['GT_frame_ids']) for s in slots]
        queries.append({'task_id':key[0], 'query_id':key[1], 'scene':scenes[key],
            'record_ids':[r['record_id'] for r in rows], 'slots':slots,
            'disjoint_pair_count':sum(not a&b for i,a in enumerate(sets) for b in sets[i+1:])})
    if not inputs:
        raise ValueError('No query-complete structural Train candidates')
    with staged_directory(output) as stage:
        write(stage/'query_inputs.json', inputs)
        write(stage/'query_structure.json', queries)
        write(stage/'structural_exclusions.json', exclusions)
        job = {'schema_version':1, 'status':'PREPARED', 'run_id':uuid.uuid4().hex, 'output':str(output),
            'frame_adapter':str(frame_adapter), 'frame_adapter_sha256':adapter_sha,
            'adapter_config_sha256':sha(frame_adapter/'adapter_config.json'),
            'frame_stage_sha256':sha(frame_adapter/'SAYCAN_STAGE.json'),
            'base_model':str(base_model), 'base_model_config_sha256':sha(base_model/'config.json'),
            'source_build':str(build), 'source_build_manifest_path':str(build/'manifest.json'),
            'source_build_manifest_sha256':sha(build/'manifest.json'), 'source_pool_sha256':sha(pool),
            'source_frame_sft_sha256':sha(build/'frame_sft_train.json'),
            'materialized_receipt_sha256':sha(build/'materialized.json'),
            'scene_path':str(scene_path), 'scene_sha256':sha(scene_path),
            'query_inputs_path':str(output/'query_inputs.json'), 'query_inputs_sha256':sha(stage/'query_inputs.json'),
            'query_structure_sha256':sha(stage/'query_structure.json'),
            'structural_exclusions_sha256':sha(stage/'structural_exclusions.json'),
            'media_sha256':media, 'runtime_hashes':{str(p):sha(p) for p in _runtime()},
            'generation':{'sample_n':4, 'max_new_tokens':max_new_tokens, 'thinking_token_budget':thinking_token_budget,
                'temperature':.9, 'top_p':1.0, 'seed':seed, 'batch_size':batch_size,
                'image_min_pixels':65536, 'image_max_pixels':262144},
            'selection':{'target_greedy_hit_fraction':.7,
                'quality_rule':'raw structural validity and current SFT2 parse/hits'},
            'records':len(inputs), 'queries':len(queries), 'model_calls_planned':5*len(inputs),
            'training_updates':0, 'split':'train'}
        job['job_identity'] = digest(job)
        write(stage/'profile.json', job)
        (stage/'profile.sha256').write_text(sha(stage/'profile.json')+'\n')
    return output/'profile.json'


def verify_profile_job(jobfile):
    jobfile = Path(jobfile).resolve()
    job = read(jobfile)
    if (sha(jobfile) != jobfile.with_suffix('.sha256').read_text().strip()
            or job.get('job_identity') != digest({k:v for k,v in job.items() if k!='job_identity'})
            or job.get('schema_version') != 1 or job.get('split') != 'train'
            or Path(job['output']) != jobfile.parent):
        raise ValueError('Difficulty job identity changed')
    build = Path(job['source_build'])
    verify_build(build)
    checks = {job['source_build_manifest_path']:job['source_build_manifest_sha256'],
        str(build/'grpo_train.jsonl'):job['source_pool_sha256'],
        str(build/'frame_sft_train.json'):job['source_frame_sft_sha256'],
        str(build/'materialized.json'):job['materialized_receipt_sha256'],
        str(Path(job['frame_adapter'])/'adapter_model.safetensors'):job['frame_adapter_sha256'],
        str(Path(job['frame_adapter'])/'adapter_config.json'):job['adapter_config_sha256'],
        str(Path(job['frame_adapter'])/'SAYCAN_STAGE.json'):job['frame_stage_sha256'],
        str(Path(job['base_model'])/'config.json'):job['base_model_config_sha256'],
        job['scene_path']:job['scene_sha256'], job['query_inputs_path']:job['query_inputs_sha256'],
        str(jobfile.parent/'query_structure.json'):job['query_structure_sha256'],
        str(jobfile.parent/'structural_exclusions.json'):job['structural_exclusions_sha256'],
        **job['runtime_hashes'], **job['media_sha256']}
    if set(job['runtime_hashes']) != {str(p) for p in _runtime()}:
        raise ValueError('Difficulty runtime identity changed')
    for path, expected in checks.items():
        if sha(path) != expected:
            raise ValueError('Difficulty prepared input changed: '+path)
    return job


def execute_profile(jobfile, *, python=sys.executable, gpu='0'):
    job = verify_profile_job(jobfile)
    if not isinstance(gpu,str) or not gpu.isdigit():
        raise ValueError('Choose exactly one local GPU for profiling')
    env = {k:v for k,v in os.environ.items() if not any(word in k.upper() for word in ['TOKEN','SECRET','API_KEY'])}
    env.update(CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    subprocess.run([str(python), str(Path(__file__).with_name('profile_worker.py')), '--job', str(Path(jobfile).resolve())], check=True, env=env)
    verify_profile_job(jobfile)
    return read(Path(job['output'])/'measurements_receipt.json')


def measurements(jobfile):
    job = verify_profile_job(jobfile)
    output = Path(job['output'])
    receipt = read(output/'measurements_receipt.json')
    if (receipt.get('schema_version') != 1 or receipt.get('status') != 'COMPLETE'
            or receipt.get('job_identity') != job['job_identity']
            or receipt.get('query_inputs_sha256') != job['query_inputs_sha256']
            or receipt.get('measurements_sha256') != sha(output/'measurements.jsonl')
            or receipt.get('frame_adapter_sha256') != job['frame_adapter_sha256']
            or receipt.get('unchanged_adapter') is not True or receipt.get('training_updates') != 0):
        raise ValueError('Difficulty measurements are incomplete or use another model/run')
    inputs = {r['record_id']:r for r in read(job['query_inputs_path'])}
    observed = _lines(output/'measurements.jsonl')
    if len(observed) != len(inputs) or len({r['record_id'] for r in observed}) != len(inputs):
        raise ValueError('Incomplete/duplicate profiling records')
    result = {}
    for row in observed:
        rid = row['record_id']
        if rid not in inputs:
            raise ValueError('Unknown profiling record')
        source = inputs[rid]
        raw, valid = row.get('raw_outputs'), row.get('generation_valid')
        if (row.get('status') != 'success' or row.get('job_identity') != job['job_identity']
                or row.get('source_row_sha256') != source['source_row_sha256']
                or not isinstance(raw,list) or len(raw)!=5 or any(not isinstance(s,str) for s in raw)
                or not isinstance(valid,list) or len(valid)!=5 or any(type(v) is not bool for v in valid)):
            raise ValueError('Invalid/infrastructure-failed profiling record')
        ids = [parse_frame(text.rsplit('</think>',1)[-1].strip(), source['frames'])['frame_id'] if ok else None for text,ok in zip(raw,valid)]
        if row.get('greedy_frame_id') != ids[0] or row.get('sampled_frame_ids') != ids[1:]:
            raise ValueError('Reported profiling FIDs differ from actual final-answer parsing')
        result[rid] = ids
    return job, result


def _select(job, predictions):
    queries = read(Path(job['output'])/'query_structure.json')
    admitted, excluded = [], []
    for q in queries:
        slots = []
        for s in q['slots']:
            flags = [fid in set(s['GT_frame_ids']) for fid in predictions[s['record_id']]]
            slots.append({**s, 'greedy_hit':int(flags[0]), 'sampled_hits':sum(flags[1:])})
        hits = sum(s['greedy_hit']+s['sampled_hits'] for s in slots)
        if hits in {0,5*len(slots)}:
            excluded.append({'task_id':q['task_id'], 'query_id':q['query_id'],
                'reason':'OBSERVED_ALL_CORRECT' if hits else 'OBSERVED_ALL_WRONG',
                'finite_probe_not_a_proof_of_unlearnability':True})
        else:
            admitted.append({**q, 'slots':slots, 'greedy_hits':sum(s['greedy_hit'] for s in slots),
                'sampled_hits':sum(s['sampled_hits'] for s in slots), 'observed_hit_fraction':hits/(5*len(slots))})
    target = len(admitted)
    selected, remaining = [], list(admitted)
    cats, scenes, tasks, difficulty = (Counter() for _ in range(4))
    proportions = Counter(q['scene'] for q in admitted)
    total_hits = total_slots = 0
    while remaining and len(selected)<target:
        n = len(selected)
        def rank(q):
            count = len(q['slots'])
            after = (total_hits+q['greedy_hits'])/(total_slots+count)
            hitbin = min(4,int(q['observed_hit_fraction']*5))
            return (int(q['disjoint_pair_count']>0),
                proportions[q['scene']]/len(admitted)*(n+1)-scenes[q['scene']],
                sum(1/(1+cats[s['category']]) for s in q['slots'])/count,
                1/(1+difficulty[hitbin]),
                -abs(after-job['selection']['target_greedy_hit_fraction']), -tasks[q['task_id']],
                digest([job['generation']['seed'],q['task_id'],q['query_id']]))
        q = max(remaining,key=rank)
        remaining.remove(q)
        selected.append(q)
        cats.update(s['category'] for s in q['slots'])
        scenes[q['scene']]+=1
        tasks[q['task_id']]+=1
        difficulty[min(4,int(q['observed_hit_fraction']*5))]+=1
        total_hits+=q['greedy_hits']
        total_slots+=len(q['slots'])
    return selected, excluded, admitted


def finalize_profile(jobfile, output):
    job, predictions = measurements(jobfile)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    selected, excluded, admitted = _select(job,predictions)
    if not selected:
        raise ValueError('No measured non-extreme query is admitted; no GRPO dataset written')
    ids = {rid for q in selected for rid in q['record_ids']}
    # Preserve exact source line bytes/order, including JSON formatting.
    source = Path(job['source_build'])/'grpo_train.jsonl'
    lines = [line for line in source.read_bytes().splitlines(keepends=True) if json.loads(line)['record_id'] in ids]
    with staged_directory(output) as stage:
        (stage/'train.jsonl').write_bytes(b''.join(lines))
        write(stage/'difficulty_exclusions.json', excluded)
        write(stage/'selected_queries.json', selected)
        receipt = {'schema_version':1, 'status':'COMPLETE', 'profile_job_path':str(Path(jobfile).resolve()),
            'profile_job_sha256':sha(jobfile), 'measurements_sha256':sha(Path(job['output'])/'measurements.jsonl'),
            'measurements_receipt_sha256':sha(Path(job['output'])/'measurements_receipt.json'),
            'source_build':job['source_build'], 'source_build_manifest_path':job['source_build_manifest_path'],
            'source_build_manifest_sha256':job['source_build_manifest_sha256'], 'source_pool_sha256':job['source_pool_sha256'],
            'frame_adapter_sha256':job['frame_adapter_sha256'], 'selected_file_sha256':sha(stage/'train.jsonl'),
            'selected_record_ids':[json.loads(line)['record_id'] for line in lines], 'selected_records':len(lines),
            'selected_queries':len(selected), 'admitted_queries':len(admitted), 'observed_extreme_queries':len(excluded),
            'runtime_hashes':job['runtime_hashes'], 'selected_queries_sha256':sha(stage/'selected_queries.json'),
            'difficulty_exclusions_sha256':sha(stage/'difficulty_exclusions.json'),
            'prediction_source':'current_profile', 'visual_quality_review_performed':False,
            'scientific_scope':'Train-only difficulty selection measured with the current Frame-SFT adapter'}
        write(stage/'selection.json',receipt)
        (stage/'selection.sha256').write_text(sha(stage/'selection.json')+'\n')
    return receipt


def verify_selection(output):
    output = Path(output).resolve()
    receipt = read(output/'selection.json')
    if (sha(output/'selection.json') != (output/'selection.sha256').read_text().strip()
            or receipt.get('status')!='COMPLETE' or receipt.get('schema_version')!=1):
        raise ValueError('Selection receipt changed or incomplete')
    job, predictions = measurements(receipt['profile_job_path'])
    checks = {receipt['profile_job_path']:receipt['profile_job_sha256'],
        str(Path(job['output'])/'measurements.jsonl'):receipt['measurements_sha256'],
        str(Path(job['output'])/'measurements_receipt.json'):receipt['measurements_receipt_sha256'],
        str(output/'train.jsonl'):receipt['selected_file_sha256'],
        str(output/'selected_queries.json'):receipt['selected_queries_sha256'],
        str(output/'difficulty_exclusions.json'):receipt['difficulty_exclusions_sha256']}
    for path,expected in checks.items():
        if sha(path)!=expected:
            raise ValueError('Selected pool proof changed: '+path)
    selected, _, _ = _select(job,predictions)
    ids = {rid for q in selected for rid in q['record_ids']}
    lines = [line for line in (Path(job['source_build'])/'grpo_train.jsonl').read_bytes().splitlines(keepends=True) if json.loads(line)['record_id'] in ids]
    if (b''.join(lines)!=(output/'train.jsonl').read_bytes()
            or [json.loads(line)['record_id'] for line in lines]!=receipt['selected_record_ids']
            or receipt['selected_records']!=len(lines)
            or receipt['frame_adapter_sha256']!=job['frame_adapter_sha256']
            or receipt['source_build']!=job['source_build']
            or receipt['source_build_manifest_path']!=job['source_build_manifest_path']
            or receipt['source_build_manifest_sha256']!=job['source_build_manifest_sha256']
            or receipt['source_pool_sha256']!=job['source_pool_sha256']
            or receipt['runtime_hashes']!=job['runtime_hashes']):
        raise ValueError('Selection no longer matches this run\'s measured raw candidate subset')
    return receipt
