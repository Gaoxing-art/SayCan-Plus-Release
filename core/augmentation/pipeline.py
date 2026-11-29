"""Shared fresh prefix, identical State-Verify inputs, and shared editing suffix."""
from __future__ import annotations

import copy
import fcntl
import math
from pathlib import Path

from . import prompts
from .protocol import atomic, freeze, identity, read, sha, verify
from .reviewer import Reviewer, ExecutionRequired


def save_stage(output, name, value):
    output = Path(output)
    freeze(output / (name + '.json'), value)
    freeze(output / (name + '.receipt.json'), dict(protocol_hash=value['protocol_hash'], data_sha256=identity(value)))
    return value


def load_stage(output, name, manifest, **dependencies):
    output = Path(output)
    value = read(output / (name + '.json'))
    receipt = read(output / (name + '.receipt.json'))
    if receipt != dict(protocol_hash=manifest['protocol_hash'], data_sha256=identity(value)):
        raise ValueError('Frozen stage integrity changed: ' + name)
    if value['protocol_hash'] != manifest['protocol_hash'] or any(value.get(k) != v for k, v in dependencies.items()):
        raise ValueError('Stage inputs changed: ' + name)
    # All downstream image/mask references must remain identical before a paid call.
    def media(obj):
        if isinstance(obj, dict):
            for path, digest in obj.get('files_sha256', {}).items():
                if sha(path) != digest:
                    raise ValueError('Frozen stage media changed: ' + path)
            for child in obj.values(): media(child)
        elif isinstance(obj, list):
            for child in obj: media(child)
    media(value)
    return value


def _crop(row, output):
    from PIL import Image
    output = Path(output)
    box = row['bbox_pixel']
    extent = [math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])]
    with Image.open(row['image_path']) as image:
        cropped = image.convert('RGB').crop(extent)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            with Image.open(output) as old:
                if old.size != cropped.size or old.convert('RGB').tobytes() != cropped.tobytes():
                    raise ValueError('Original context crop differs')
        else:
            cropped.save(output)
    return str(output)


def materialize(output, videos):
    """CPU extraction for the NEW raw pool; never reads old frame requests."""
    import cv2
    import hashlib
    from PIL import Image
    from core.evaluation.official_evaluator import FrameExtractor
    output = Path(output).resolve()
    manifest = verify(output)
    pool = read(output / 'candidates.json')
    rows = pool['ready'] + pool['donors']
    tasks = {x['task_id']: x for x in read(manifest['tasks_path'])['results']}
    grouped = {}
    for row in rows:
        if str(tasks[row['task_id']]['split']).strip().casefold() != 'train':
            raise ValueError('Non-Train source')
        grouped.setdefault(row['task_id'], {})[row['frame_index']] = row
    extractor = FrameExtractor()
    try:
        for task_id, frames in sorted(grouped.items()):
            meta = tasks[task_id]
            video = (Path(videos).resolve() / meta['video_path']).resolve()
            if not video.is_relative_to(Path(videos).resolve()) or not video.is_file() or video.stat().st_size != meta['video_bytes']:
                raise ValueError('Exact benchmark video missing or size differs: ' + str(video))
            cap = cv2.VideoCapture(str(video))
            try:
                if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != meta['frames']:
                    raise ValueError('Video frame count differs')
            finally:
                cap.release()
            specs = [dict(original_frame_idx=i, path=str(output / row['image_path']),
                          width=row['width'], height=row['height']) for i, row in sorted(frames.items())]
            extractor.ensure_frames(dict(task_id=task_id, actual_video_path=str(video), video_start_frame=0, frames=specs))
    finally:
        extractor.close()
    bound = []
    for row in rows:
        item = dict(row, source_image_relative=row['image_path'], image_path=str(output / row['image_path']))
        with Image.open(item['image_path']) as image:
            if image.size != (row['width'], row['height']):
                raise ValueError('Decoded dimensions differ')
            item['decoded_pixels_sha256'] = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
        item['image_sha256'] = sha(item['image_path'])
        bound.append(item)
    freeze(output / 'original_media.json', bound)
    freeze(output / 'media_receipt.json', dict(protocol_hash=manifest['protocol_hash'], rows_sha256=identity(bound)))
    return dict(status='ORIGINAL_MEDIA_MATERIALIZED', candidates=len(bound), API_calls=0, GPU_started=False)


def load_media(output):
    import hashlib
    from PIL import Image
    output = Path(output)
    rows = read(output / 'original_media.json')
    receipt = read(output / 'media_receipt.json')
    manifest = read(output / 'manifest.json')
    if receipt != dict(protocol_hash=manifest['protocol_hash'], rows_sha256=identity(rows)):
        raise ValueError('Frozen original media registry changed')
    pool = read(output / 'candidates.json')
    originals = {x['id']: x for x in pool['ready'] + pool['donors']}
    if len(rows) != len(originals) or len({x['id'] for x in rows}) != len(rows):
        raise ValueError('Original media coverage differs from raw pool')
    for row in rows:
        source = originals[row['id']]
        for key, value in source.items():
            if key != 'image_path' and row.get(key) != value:
                raise ValueError('Original candidate metadata changed: ' + key)
        if row['source_image_relative'] != source['image_path']:
            raise ValueError('Original image binding differs')
        expected = (output / source['image_path']).resolve()
        if not expected.is_relative_to(output.resolve()) or Path(row['image_path']).resolve() != expected or sha(expected) != row['image_sha256']:
            raise ValueError('Original image path or hash changed')
        with Image.open(expected) as image:
            if image.size != (row['width'], row['height']) or hashlib.sha256(image.convert('RGB').tobytes()).hexdigest() != row['decoded_pixels_sha256']:
                raise ValueError('Decoded original image changed')
    return rows


def load_prefix(output, manifest):
    """Verify both freshly decoded media and this run's generated names."""
    from .naming import load_names
    rows = load_media(output)
    named, excluded = load_names(output, manifest, rows)
    naming_sha=identity(dict(named=named,exclusions=excluded))
    reason=load_stage(output,'reason_filter_stage',manifest,media_sha256=identity(rows),naming_sha256=naming_sha)
    sample=load_stage(output,'donor_samples',manifest,reason_filter_sha256=identity(reason))
    foreground=load_stage(output,'foreground_stage',manifest,donor_samples_sha256=identity(sample))
    selection=load_stage(output,'donor_selection',manifest,foreground_stage_sha256=identity(foreground))
    return load_stage(output, 'common_prefix', manifest, media_sha256=identity(rows),
                      naming_sha256=naming_sha,reason_filter_sha256=identity(reason),
                      donor_samples_sha256=identity(sample),foreground_stage_sha256=identity(foreground),
                      donor_selection_sha256=identity(selection),active_verifiers=manifest['config']['active_verifiers'])


def _review(client, phase, payload, images, *, endpoint=None, context=()):
    prompts.validate_request(phase,payload,images)
    return client.review(phase, payload, images, endpoint=endpoint,
                         validator=lambda value: prompts.validate(phase, value, required_context=context,
                             expected_category=payload.get('expected_category')))


def common_prefix(output, manifest, client, backend):
    output = Path(output)
    rows = load_media(output)
    from .naming import load_names
    named, exclusions = load_names(output, manifest, rows)
    naming_sha256 = identity(dict(named=named, exclusions=exclusions))
    if (output / 'common_prefix.json').exists():
        return load_prefix(output,manifest)
    ready = [r for r in named if r['category'] == 'READY']
    donors = [r for r in named if r['category']!='READY']
    reasons={}
    for row in named:
        if row['category'] == 'READY':
            continue
        payload = {k: row.get(k) for k in ['object_name','source_reason','source_hop_num','source_infeasible_category']}
        payload['source_state']=row['category']
        result = _review(client, 'reason_filter', payload, [])
        reasons[row['id']]=result
        if result['decision'] not in {'KEEP','CONDITIONAL'}:
            exclusions.append(dict(id=row['id'], stage='reason_filter', result=result))
    reason_stage=dict(protocol_hash=manifest['protocol_hash'],media_sha256=identity(rows),naming_sha256=naming_sha256,
        results=reasons,all_current_original_donors_evaluated=len(reasons),target_query_conditioned=False)
    save_stage(output,'reason_filter_stage',reason_stage)
    from .donor_selection import sample_groups,best2
    pairing=manifest['config']['pairing']
    groups=sample_groups(ready,donors,reasons,manifest['config']['seed'],pairing['max_donors_per_target_category'])
    sampling_stage=dict(protocol_hash=manifest['protocol_hash'],reason_filter_sha256=identity(reason_stage),groups=groups,
        no_refill_after_gate1_or_gate2=True)
    save_stage(output,'donor_samples',sampling_stage)
    bydonor={r['id']:dict(r,reason_filter=reasons[r['id']]) for r in donors}
    sampled_ids=sorted({did for group in groups for did in group['sampled_ids']})
    sampled=[bydonor[did] for did in sampled_ids]
    assets = backend.segment(sampled) if sampled else {}
    if set(assets)!=set(sampled_ids):raise ValueError('SAM assets must exactly cover the frozen sampled donor union')
    foreground={}
    for row in sampled:
        asset = assets[row['id']]
        if asset['status'] != 'PASS':
            exclusions.append(dict(id=row['id'], stage='segmentation', result=asset['status']))
            continue
        payload = dict(candidate_id=row['id'], object_name=row['object_name'],
                       inspection_image='actual SAM2 foreground; main subject and key state recognizable, identity strict')
        result = _review(client, 'foreground_check', payload, [asset['foreground_path']])
        foreground[row['id']]=result
        if result['decision'] == 'PASS':
            bydonor[row['id']].update(donor_asset=asset,foreground_check=result)
        else:
            exclusions.append(dict(id=row['id'], stage='foreground_check', result=result))
    foreground_stage=dict(protocol_hash=manifest['protocol_hash'],donor_samples_sha256=identity(sampling_stage),
        assets=assets,results=foreground)
    save_stage(output,'foreground_stage',foreground_stage)
    selected_groups=[best2(group,bydonor,assets,foreground,client,prompts.validate,prompts.validate_request) for group in groups]
    selection_stage=dict(protocol_hash=manifest['protocol_hash'],foreground_stage_sha256=identity(foreground_stage),
        groups=selected_groups,common_model=manifest['config']['common']['model'],no_refill_after_gate1_or_gate2=True)
    save_stage(output,'donor_selection',selection_stage)
    byready={r['id']:r for r in ready}
    jobs=[]
    for group in selected_groups:
        for did in group['selected_ids']:
            target,donor=byready[group['ready_id']],bydonor[did]
            case=identity(['fresh',manifest['config']['seed'],target['id'],did,group['expected_category']])[:24]
            jobs.append(dict(case_id=case,ready=target,donor=donor,category=group['expected_category'],
                donor_asset=assets[did],required_context=donor['reason_filter']['required_context'],
                selection_group_id=group['group_id']))
    frozen = dict(protocol_hash=manifest['protocol_hash'], active_verifiers=manifest['config']['active_verifiers'],
                  media_sha256=identity(rows), naming_sha256=naming_sha256, jobs=jobs, exclusions=exclusions,
                  named_candidates=len(named), ready=len(ready), foreground_passed=sum(x['decision']=='PASS' for x in foreground.values()),
                  sampled_donors=len(sampled_ids),best2_selected=len(jobs),
                  reason_filter_sha256=identity(reason_stage),donor_samples_sha256=identity(sampling_stage),
                  foreground_stage_sha256=identity(foreground_stage),donor_selection_sha256=identity(selection_stage))
    save_stage(output, 'common_prefix', frozen)
    return frozen


def state_inputs(job):
    payload = dict(candidate_id=job['donor']['id'], target_query=job['ready']['query_text'],
                   object_name=job['donor']['object_name'], expected_category=job['category'],
                   scene_bucket=job['ready']['scene_bucket'],source_reason_state_hint=job['donor']['source_reason'])
    images = [job['donor_asset']['foreground_path']]
    prompts.validate_request('state_verify',payload,images)
    return payload, images


def verify_states(output, manifest, client, prefix):
    arms = manifest['config']['active_verifiers']
    human = None
    if 'human' in arms:
        from .human import load_decisions
        human = load_decisions(output, manifest, prefix)
    human_sha256 = identity(human) if human is not None else None
    if (Path(output) / 'state_verification.json').exists():
        return load_stage(output, 'state_verification', manifest, common_prefix_sha256=identity(prefix),
                          human_decisions_sha256=human_sha256, active_verifiers=arms)
    results, cohort = {}, []
    for job in prefix['jobs']:
        payload, images = state_inputs(job)
        fingerprint = identity(dict(prompt=manifest['prompts']['state_verify'], payload=payload,
                                    images_sha256=[sha(p) for p in images], decoding=manifest['config']['decoding']))
        cohort.append(dict(case_id=job['case_id'], input_sha256=fingerprint))
        results[job['case_id']]={}
        for arm in arms:
            if arm=='human':
                result=copy.deepcopy(human[job['case_id']])
            else:
                raw=_review(client,'state_verify',copy.deepcopy(payload),list(images),endpoint=arm)
                result=dict(decision='PASS' if raw['decision']=='PASS' else 'REJECT',
                    explanation=raw['query_alignment'] if raw['decision']=='PASS' else raw['rejection_reason'],raw_gate2=raw)
            results[job['case_id']][arm]=result
    frozen = dict(protocol_hash=manifest['protocol_hash'], common_prefix_sha256=identity(prefix),
                  human_decisions_sha256=human_sha256, active_verifiers=list(arms), cohort=cohort, decisions=results)
    save_stage(output, 'state_verification', frozen)
    return frozen


def render_suffix(output, manifest, client, backend, prefix, state, gpu='0'):
    """Generate each passing pair once: all arms share the same post-verifier pixels."""
    output = Path(output)
    arms = manifest['config']['active_verifiers']
    if (output / 'COMPLETE.json').exists():
        completed = load_stage(output, 'COMPLETE', manifest, state_verification_sha256=identity(state), active_verifiers=arms)
        for arm in arms:
            cases = read(output / 'accepted' / (arm + '.json'))
            if identity(cases) != completed['accepted_sha256'][arm] or len(cases) != completed['accepted'][arm]:
                raise ValueError('Completed accepted cohort changed')
            for row in cases:
                if row['protocol_hash'] != manifest['protocol_hash'] or state['decisions'][row['case_id']][arm]['decision'] != 'PASS' or sha(row['final_image_path']) != row['final_image_sha256']:
                    raise ValueError('Completed scene identity or pixels changed')
        return completed
    jobs = {j['case_id']: j for j in prefix['jobs'] if any(state['decisions'][j['case_id']][a]['decision'] == 'PASS' for a in arms)}
    ready = {j['ready']['id']: j['ready'] for j in jobs.values()}
    masks = backend.segment(list(ready.values())) if ready else {}
    traces = {case: [] for case in jobs}
    terminal = {}
    for case, job in jobs.items():
        if masks[job['ready']['id']]['status'] != 'PASS':
            terminal[case] = 'READY_SEGMENTATION_FAILED'
            traces[case].append(dict(attempt=0, decision='READY_SEGMENTATION_FAILED', feedback=masks[job['ready']['id']]['status']))
    accepted = {}
    for attempt in range(1, manifest['config']['max_placement_attempts'] + 1):
        pending, active = [], {}
        for case, job in sorted(jobs.items()):
            if case in accepted or case in terminal:
                continue
            asset = masks[job['ready']['id']]
            if asset['status'] != 'PASS':
                continue
            folder = output / 'workers/renders' / case / ('attempt-' + str(attempt))
            payload, images = backend.plan_request(job, asset, traces[case], folder)
            plan = _review(client, 'placement', payload, images)
            info, position = backend.prepare(job, asset, plan, traces[case], folder, attempt)
            if info is None:
                traces[case].append(dict(attempt=attempt, bbox_pixel=position.get('bbox_pixel'), decision='INVALID_PLACEMENT', feedback=position))
                continue
            # Native seed is case/attempt based, not arm based.
            pending.append(info); active[case] = (job, info)
        generated = backend.render_many(pending, gpu=gpu) if pending else {}
        for case, (job, info) in active.items():
            generation = generated[case]
            if not generation.get('program_pass'):
                traces[case].append(dict(attempt=attempt, bbox_pixel=generation.get('actual_bbox_pixel'), decision='PROGRAM_REJECT', feedback=generation['checks']))
                continue
            payload, images = backend.review_request(job, info, generation)
            verdict = _review(client, 'visual_review', payload, images, context=job['required_context'])
            trace = dict(attempt=attempt, bbox_pixel=generation['actual_bbox_pixel'], decision=verdict['decision'], feedback=verdict['explanation'])
            traces[case].append(trace)
            if verdict['decision'] == 'ACCEPT':
                accepted[case] = dict(status='KEEP', synthetic_id='fresh_' + case, case_id=case,
                    category=job['category'], object_name=job['donor']['object_name'], query_text=job['ready']['query_text'],
                    original_ready=job['ready'], donor=job['donor'], required_context=job['required_context'],
                    final_image_path=generation['final_image_path'], final_image_sha256=generation['final_image_sha256'],
                    actual_bbox_norm1000=info['object_bbox_norm1000'], actual_bbox_pixel=info['object_bbox_pixel'],
                    generation=generation, visual_review=verdict, protocol_hash=manifest['protocol_hash'])
        atomic(output / 'render_progress.json', dict(traces=traces, accepted=list(accepted)))
    outcomes = {}
    for job in prefix['jobs']:
        case = job['case_id']; outcomes[case] = {}
        for arm in arms:
            decision = state['decisions'][case][arm]['decision']
            outcomes[case][arm] = ('STATE_' + decision if decision != 'PASS' else
                'ACCEPTED' if case in accepted else terminal.get(case, 'PLACEMENT_OR_REVIEW_EXHAUSTED'))
    from collections import Counter
    outcome_counts = {arm: dict(Counter(row[arm] for row in outcomes.values())) for arm in arms}
    accepted_hashes = {}
    for arm in arms:
        rows = [dict(row, state_verifier=arm) for case, row in sorted(accepted.items()) if state['decisions'][case][arm]['decision'] == 'PASS']
        freeze(output / 'accepted' / (arm + '.json'), rows)
        accepted_hashes[arm] = identity(rows)
    result = dict(protocol_hash=manifest['protocol_hash'], state_verification_sha256=identity(state), traces=traces,
                  accepted={arm: sum(state['decisions'][case][arm]['decision'] == 'PASS' for case in accepted) for arm in arms},
                  active_verifiers=list(arms),
                  unique_generated_accepted=len(accepted), old_images_reused=False, accepted_sha256=accepted_hashes,
                  common_cohort_cases=len(prefix['jobs']), outcomes=outcomes, outcome_counts=outcome_counts,
                  raw_candidates={k: len(read(output / 'candidates.json')[k]) for k in ['ready', 'donors']},
                  common_exclusion_counts=dict(Counter(x['stage'] for x in prefix['exclusions'])))
    save_stage(output, 'COMPLETE', result)
    return result


def run(output, *, stage='all', execute=False, gpu='0', reviewer=None, backend=None, namer=None):
    from .backend import NativeBackend
    from .naming import generate_names, load_names
    if type(execute) is not bool:
        raise TypeError('execute must be a boolean')
    output = Path(output).resolve()
    with (output / '.controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = verify(output)
        if stage not in {'naming', 'common', 'state', 'render', 'all'}:
            raise ValueError('Unknown stage')
        if not execute:
            return dict(status='PLAN_ONLY', run_id=manifest['run_id'], protocol_hash=manifest['protocol_hash'],
                        active_verifiers=manifest['config']['active_verifiers'],
                        API_calls=0, GPU_started=False, naming_status='GENERATE_WITH_QWEN27B',
                        counts={k: len(read(output / 'candidates.json')[k]) for k in ['ready', 'donors']})
        rows = load_media(output)
        if stage == 'naming':
            named, excluded = (namer or generate_names)(output, manifest, rows, execute=True, gpu=gpu)
            return dict(stage='NAMING_COMPLETE', named=len(named), excluded=len(excluded),
                        naming_source='this_run_Qwen27B', run_id=manifest['run_id'])
        if stage in {'state', 'render'} and not (output / 'common_prefix.json').exists():
            raise ValueError('Run the common stage first; no implicit prefix requests')
        if stage == 'render' and not (output / 'state_verification.json').exists():
            raise ValueError('Run State-Verify first; no implicit verifier requests')
        if stage != 'all':
            load_names(output, manifest, rows)  # No implicit Qwen GPU call in a later stage.
        arms = manifest['config']['active_verifiers']
        selected_endpoints = {arm: manifest['config']['state_verifiers'][arm] for arm in arms if arm != 'human'}
        config = dict(manifest['config'], state_verifiers=selected_endpoints,
                      prompts=manifest['prompts'], protocol_hash=manifest['protocol_hash'])
        client = reviewer or Reviewer(output, config, execute=execute)
        injected_backend = backend is not None
        backend = backend or NativeBackend(manifest['config']['backend'], output / 'workers', execute=execute)
        if reviewer is None:
            client.preflight()
        if not injected_backend:
            backend.preflight()
        if stage == 'all':
            (namer or generate_names)(output, manifest, rows, execute=True, gpu=gpu)
        prefix = common_prefix(output, manifest, client, backend)
        if 'human' in arms:
            from .human import prepare_queue
            prepare_queue(output, manifest, prefix)
        if stage == 'common':
            return dict(stage='COMMON_COMPLETE', jobs=len(prefix['jobs']), active_verifiers=arms,
                        human_review_queue=str(output / 'human/queue.json') if 'human' in arms else None)
        state = verify_states(output, manifest, client, prefix)
        if stage == 'state':
            return dict(stage='STATE_COMPLETE', cases=len(state['decisions']))
        return render_suffix(output, manifest, client, backend, prefix, state, gpu=gpu)
