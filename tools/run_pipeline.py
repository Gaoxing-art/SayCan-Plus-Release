"""Plan or explicitly run the from-raw SayCan+ chain; human verification is optional."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_config(path, **overrides):
    c = json.loads(Path(path).read_text())
    required = {'schema_version','assets','dataset','model','augmentation_config','verifiers',
        'cpu_python','sft_python','grpo_python','inference_python','gpu','sft_world_size',
        'sft_micro_batch','sft_accumulation','grpo_world_size','grpo_method','grpo_steps',
        'data_seed','sft_seed','grpo_seed','test_split'}
    optional = {'cached_image_labels', 'task_ids', 'profile_max_new_tokens', 'profile_thinking_token_budget'}
    c.update({key: value for key, value in overrides.items() if value is not None})
    if not required <= set(c) <= required | optional or c['schema_version'] != 3:
        raise ValueError('Unexpected pipeline configuration')
    if (not isinstance(c['verifiers'], list) or not c['verifiers']
            or len(set(c['verifiers'])) != len(c['verifiers'])
            or not set(c['verifiers']) <= {'human','gemini','claude','kimi'}):
        raise ValueError('Select explicit, distinct verifier routes')
    if c['grpo_method'] not in {'ReFiD-GRPO','ReFiD','GRPO'} or type(c['grpo_steps']) is not int or c['grpo_steps'] not in [1,30,60,90]:
        raise ValueError('Select supported GRPO method and a 1/30/60/90 step endpoint')
    if c['test_split'] not in {'val','test'} or c['grpo_world_size'] not in [4,8]:
        raise ValueError('Invalid split or GRPO world size')
    for key in ['sft_world_size','sft_micro_batch','sft_accumulation']:
        if c[key] is not None and (type(c[key]) is not int or c[key] < 1):
            raise ValueError('Positive ' + key + ' or null (paper recipe) required')
    for key in ['data_seed','sft_seed','grpo_seed']:
        if type(c[key]) is not int or not 0 <= c[key] < 2**31:
            raise ValueError('Nonnegative 31-bit ' + key + ' required')
    for key in ['assets','dataset','model','augmentation_config']:
        p = Path(c[key])
        c[key] = str((REPO / p).resolve() if not p.is_absolute() else p.resolve())
    if c.get('cached_image_labels') is not None:
        if len(c['verifiers']) != 1:
            raise ValueError('Choose one verifier recipe for the cached image labels')
        c['cached_image_labels'] = str(Path(c['cached_image_labels']).resolve())
    if c.get('task_ids') is not None:
        ids = c['task_ids']
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i <= 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('Provide distinct positive task IDs')
    maximum = c.get('profile_max_new_tokens', 1536)
    thinking = c.get('profile_thinking_token_budget', 1024)
    if type(maximum) is not int or type(thinking) is not int or not 0 < thinking < maximum:
        raise ValueError('Profile thinking token budget must be positive and below max new tokens')
    return c


def steps(config, output):
    c, root = config, Path(output).resolve()
    raw, aug = root/'benchmark', root/'augmentation'
    entries = []
    def add(name, python, script, args, markers, arm=None):
        entries.append(dict(name=name, command=[c[python], str(REPO/'tools'/script), *map(str,args)],
                            markers=list(map(str,markers)), arm=arm))
    cached = c.get('cached_image_labels')
    task_filter = ['--task-ids', *c['task_ids']] if c.get('task_ids') else []
    add('raw_build','cpu_python','build_benchmark_inputs.py',
        ['--mode','build','--benchmark-root',c['dataset'],
         '--videos-root',c['dataset'],'--output',raw,'--seed',c['data_seed'],*task_filter], [raw/'manifest.json'])
    add('raw_frames','cpu_python','build_benchmark_inputs.py',
        ['--mode','materialize','--videos-root',c['dataset'],'--output',raw], [raw/'materialized.json'])
    if not cached:
        add('augmentation_prepare','cpu_python','run_augmentation.py',
            ['prepare','--dataset',c['dataset'],'--config',c['augmentation_config'],
             '--benchmark-build',raw,'--output',aug,'--verifiers',*c['verifiers'],*task_filter], [aug/'manifest.json'])
        add('augmentation_frames','cpu_python','run_augmentation.py',
            ['materialize','--videos',c['dataset'],'--output',aug], [aug/'media_receipt.json', aug/'original_media.json'])
        add('augmentation_generate','cpu_python','run_augmentation.py',
            ['run','--output',aug,'--execute','--gpu',c['gpu']], [aug/'COMPLETE.json'])
    for arm in c['verifiers']:
        run = root/arm
        image, frame, profile, selected, grpo = (run/x for x in ['image_sft','frame_sft','profile','selected','grpo'])
        labels = Path(cached) if cached else run/'image_labels.json'
        if not cached:
            add(arm+'_labels','cpu_python','build_fresh_augmentation_dataset.py',
                ['--run',aug,'--verifier',arm,'--include-original-base','--benchmark-build',raw,
                 '--output',labels], [labels,labels.with_suffix('.audit.json')], arm)
        shared = ['--model',c['model'],'--run-name',arm,'--recipe',arm,'--seed',c['sft_seed']]
        for flag, key in [('--world-size','sft_world_size'),('--micro-batch','sft_micro_batch'),('--accumulation','sft_accumulation')]:
            if c[key] is not None:
                shared += [flag,c[key]]
        add(arm+'_image_prepare','cpu_python','train_sft.py',
            ['prepare','--stage','image','--dataset',labels,'--output',image,*shared,
             *(['--image-data-origin','cached'] if cached else [])], [image/'job.json',image/'job.sha256'], arm)
        add(arm+'_image_train','sft_python','train_sft.py',
            ['execute','--job',image/'job.json'], ['{image_parent}/SAYCAN_STAGE.json','{image_parent}/adapter_model.safetensors'], arm)
        add(arm+'_frame_prepare','cpu_python','train_sft.py',
            ['prepare','--stage','frame','--dataset',raw/'frame_sft_train.json','--image-parent','{image_parent}','--output',frame,*shared],
            [frame/'job.json',frame/'job.sha256'], arm)
        add(arm+'_frame_train','sft_python','train_sft.py',
            ['execute','--job',frame/'job.json'], ['{frame_parent}/SAYCAN_STAGE.json','{frame_parent}/adapter_model.safetensors'], arm)
        profile_flags = []
        for key, flag in [('profile_max_new_tokens', '--max-new-tokens'),
                          ('profile_thinking_token_budget', '--thinking-token-budget')]:
            if key in c:
                profile_flags.extend([flag, c[key]])
        add(arm+'_profile_prepare','cpu_python','profile_grpo_pool.py',
            ['prepare','--benchmark-build',raw,'--frame-adapter','{frame_parent}','--model',c['model'],
             '--output',profile,'--seed',c['grpo_seed'],*profile_flags],
            [profile/'profile.json'], arm)
        add(arm+'_profile_measure','cpu_python','profile_grpo_pool.py',
            ['execute','--job',profile/'profile.json','--python',c['inference_python'],'--gpu',c['gpu']],
            [profile/'measurements_receipt.json',profile/'measurements.jsonl'], arm)
        add(arm+'_profile_select','cpu_python','profile_grpo_pool.py',
            ['finalize','--job',profile/'profile.json','--output',selected],
            [selected/'selection.json',selected/'train.jsonl'], arm)
        add(arm+'_grpo_prepare','cpu_python','train_grpo.py',
            ['prepare','--method',c['grpo_method'],'--dataset',selected/'train.jsonl','--assets',c['assets'],
             '--model',c['model'],'--frame-adapter','{frame_parent}','--image-adapter','{image_parent}',
             '--output',grpo,'--world-size',c['grpo_world_size'],'--max-steps',c['grpo_steps'],'--seed',c['grpo_seed']],
            [grpo/'job.json'], arm)
        add(arm+'_grpo_train','grpo_python','train_grpo.py',
            ['run','--job',grpo/'job.json'], [grpo/'outputs'/('global_step_'+str(c['grpo_steps']))/'COMMITTED.json',
             grpo/'outputs'/('global_step_'+str(c['grpo_steps']))/'actor/lora_adapter/adapter_model.safetensors',
             grpo/'outputs'/('global_step_'+str(c['grpo_steps']))/'actor/lora_adapter/adapter_config.json'], arm)
        add(arm+'_verify_benchmark','cpu_python','build_benchmark_inputs.py',
            ['--mode','verify','--output',raw], [raw/'manifest.json'], arm)
        add(arm+'_inference','inference_python','infer_dual_adapter.py',
            ['--inputs',raw/'inference'/(c['test_split']+'_positive.json'),'--model',c['model'],
             '--benchmark-build',raw,
             '--frame-adapter',grpo/'outputs'/('global_step_'+str(c['grpo_steps']))/'actor/lora_adapter',
             '--image-adapter','{image_parent}','--grpo-job',grpo/'job.json',
             '--output',run/'predictions.json'], [run/'predictions.json',run/'predictions.lineage.json'], arm)
        add(arm+'_evaluation','cpu_python','evaluate_dual_adapter.py',
            ['--rows',raw/'eval'/(c['test_split']+'.json'),'--predictions',run/'predictions.json','--output',run/'metrics.json'],
            [run/'metrics.json'], arm)
    return entries


def _code_hashes():
    paths = list((REPO/'core').rglob('*.py')) + list((REPO/'tools').glob('*.py'))
    paths += list((REPO/'data/prompts').glob('*')) + list((REPO/'configs').rglob('*.json'))
    return {str(p.relative_to(REPO)):sha(p) for p in sorted(paths) if p.is_file()}


def verify_existing_context(output):
    """Resume verifies upstream pixels/exports even when every stage is skipped."""
    raw, aug = Path(output)/'benchmark', Path(output)/'augmentation'
    if (raw/'manifest.json').exists():
        from core.data_preparation.benchmark import verify_build
        verify_build(raw)
        if (raw/'materialized.json').exists():
            receipt=json.loads((raw/'materialized.json').read_text())
            if receipt.get('build_manifest_sha256') != sha(raw/'manifest.json'):
                raise ValueError('Video-decode receipt changed')
            if receipt.get('status') == 'COMPLETE':
                expected={f['path'] for r in json.loads((raw/'frame_requests.json').read_text()) for f in r['frames']}
                if expected != set(receipt['frames']):raise ValueError('Decoded frame coverage changed')
            for path,value in receipt['frames'].items():
                if sha(path)!=value:raise ValueError('Decoded frame changed: '+path)
    if (aug/'manifest.json').exists():
        from core.augmentation.protocol import verify,identity,read
        from core.augmentation.pipeline import load_media,load_prefix,load_stage
        manifest=verify(aug)
        if (aug/'original_media.json').exists():load_media(aug)
        if any((aug/name).exists() for name in ['common_prefix.json','state_verification.json','COMPLETE.json']):
            prefix=load_prefix(aug,manifest)
            if (aug/'COMPLETE.json').exists():
                human_sha=None
                arms=manifest['config']['active_verifiers']
                if 'human' in arms:
                    from core.augmentation.human import load_decisions
                    human_sha=identity(load_decisions(aug,manifest,prefix))
                state=load_stage(aug,'state_verification',manifest,common_prefix_sha256=identity(prefix),
                                 human_decisions_sha256=human_sha,active_verifiers=arms)
                done=load_stage(aug,'COMPLETE',manifest,state_verification_sha256=identity(state),active_verifiers=arms)
                for arm in arms:
                    accepted=read(aug/'accepted'/(arm+'.json'))
                    if identity(accepted)!=done['accepted_sha256'][arm]:raise ValueError('Accepted data changed')
                    for case in accepted:
                        if sha(case['final_image_path'])!=case['final_image_sha256']:
                            raise ValueError('Accepted image changed')


def preparation_output(item):
    name = item['name']
    if name not in {'raw_build', 'augmentation_prepare'} and not name.endswith(
            ('_image_prepare', '_frame_prepare', '_profile_prepare', '_grpo_prepare', '_profile_select')):
        return None
    return Path(item['command'][item['command'].index('--output') + 1])


def recover_preparation(saved, plan):
    pending = saved.get('preparing')
    if pending is None:
        return
    item = next((x for x in plan if x['name'] == pending['stage']), None)
    target = preparation_output(item) if item else None
    if target is None or str(target) != pending['output'] or pending['stage'] in saved['completed']:
        raise ValueError('Invalid interrupted preparation receipt')
    if target.is_symlink():
        raise ValueError('Interrupted preparation output is a symlink')
    if target.exists():
        if any((target / name).exists() for name in ['outputs', 'reports', 'control.json', 'execution.json']):
            raise ValueError('Interrupted preparation contains execution artifacts; preserve and inspect it before retry')
        backup = target.with_name('.' + target.name + '.interrupted-' + uuid.uuid4().hex)
        target.rename(backup)
        saved.setdefault('recovered_preparations', []).append(dict(stage=pending['stage'], backup=str(backup)))
    saved.pop('preparing')


def cached_label_identity(path):
    from core.training.preparation import validate_records
    source = Path(path)
    payload = source.read_bytes()
    rows = validate_records(json.loads(payload), 'image', source)
    media = sorted({image for row in rows for image in row['images']})
    audit = source.with_suffix('.audit.json')
    return dict(source=str(source), source_sha256=hashlib.sha256(payload).hexdigest(),
                records=len(rows), media_sha256={name: sha(name) for name in media},
                audit_sha256=sha(audit) if audit.is_file() else None)


def cache_context(config):
    if not config.get('cached_image_labels'):
        return None, {}
    cache = cached_label_identity(config['cached_image_labels'])
    summary = dict(image_data_origin='cached', cached_image_labels=cache['source'],
                   labels_sha256=cache['source_sha256'], label_records=cache['records'],
                   distinct_images=len(cache['media_sha256']), task_ids=config.get('task_ids'),
                   verifier=config['verifiers'][0])
    return cache, summary


def run(config, output, *, execute=False, runner=subprocess.run):
    output = Path(output).resolve()
    plan = steps(config, output)
    if not execute:
        _, context = cache_context(config)
        return dict(status='PLAN_ONLY', GPU_work=False, paid_API_calls=0, commands=plan, **context)
    # Explicit execution is required; validate interpreter availability before raw extraction.
    for key in ['cpu_python','sft_python','grpo_python','inference_python']:
        if not shutil.which(config[key]):
            raise FileNotFoundError('Configure installed environment: ' + config[key])
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.pipeline.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        journal = output/'pipeline.json'
        cache, context = cache_context(config)
        if cache is not None:
            print(json.dumps(context), flush=True)
        identity = dict(config=config, code=_code_hashes(), output=str(output))
        if cache is None:
            identity['augmentation_config_sha256'] = sha(config['augmentation_config'])
        else:
            identity['image_label_cache'] = cache
        fingerprint = digest(identity)
        if journal.exists():
            saved = json.loads(journal.read_text())
            if cache is not None and saved.get('image_label_cache') != cache:
                raise ValueError('Cached image labels, audit or media changed; use a new run directory')
            if saved['fingerprint'] != fingerprint:
                raise ValueError('Pipeline config/code/output changed; use a new run directory')
            recover_preparation(saved, plan)
            verify_existing_context(output)
        else:
            saved = dict(fingerprint=fingerprint, config=config, completed={})
            if cache is not None:
                saved.update(image_label_cache=cache, image_data_origin='cached')
        def save():
            temp = journal.with_suffix('.tmp')
            temp.write_text(json.dumps(saved, indent=2)+'\n')
            temp.replace(journal)
        save()
        def resolve(value, arm):
            if '{image_parent}' in value:
                from tools.latest_checkpoint import latest
                value = value.replace('{image_parent}',latest(output/arm/'image_sft/outputs'))
            if '{frame_parent}' in value:
                from tools.latest_checkpoint import latest
                value = value.replace('{frame_parent}',latest(output/arm/'frame_sft/outputs'))
            return value
        for item in plan:
            command = [resolve(value,item['arm']) for value in item['command']]
            existing = saved['completed'].get(item['name'])
            if existing:
                if command != existing['command'] or any(sha(p)!=h for p,h in existing['markers'].items()):
                    raise ValueError('Completed stage changed: '+item['name'])
                continue
            if cache is not None and item['name'].endswith('_image_prepare'):
                if cached_label_identity(cache['source']) != cache:
                    raise ValueError('Cached image labels, audit or media changed before Image SFT')
            target = preparation_output(item)
            if target is not None:
                if target.exists() or target.is_symlink():
                    raise FileExistsError('Unowned preparation output; preserve it and choose a new run: ' + str(target))
                saved['preparing'] = dict(stage=item['name'], output=str(target))
                save()
            print(json.dumps(dict(stage=item['name'],command=command)),flush=True)
            result = runner(command,cwd=REPO)
            if (result.returncode == 3 and item['name'] == 'augmentation_generate'
                    and 'human' in config['verifiers']):
                saved['status'] = 'AWAITING_HUMAN_REVIEW'
                saved.pop('last_failure', None)
                save()
                return dict(status='AWAITING_HUMAN_REVIEW', run=str(output),
                            queue=str(output/'augmentation/human/queue.json'),
                            template=str(output/'augmentation/human/response_template.json'),
                            reviews=str(output/'augmentation/human/reviews.json'),
                            next_step='Complete and import the reviews, then repeat this pipeline command')
            if result.returncode:
                saved['last_failure'] = dict(stage=item['name'],returncode=result.returncode)
                save()
                raise RuntimeError('Stage stopped: '+item['name']+'; inspect its logs/receipts before retry')
            if saved.get('status') == 'AWAITING_HUMAN_REVIEW':
                saved.pop('status')
            if cache is not None and item['name'].endswith('_image_prepare'):
                job = json.loads((target/'job.json').read_text())
                if (job['source_sha256'] != cache['source_sha256'] or job['media_sha256'] != cache['media_sha256']
                        or job.get('source_audit', {}).get('sha256') != cache['audit_sha256']):
                    raise ValueError('Prepared Image SFT differs from the verified cache')
            markers = [resolve(p,item['arm']) for p in item['markers']]
            saved['completed'][item['name']] = dict(command=command,markers={p:sha(p) for p in markers})
            saved.pop('last_failure',None)
            saved.pop('preparing',None)
            save()
        saved['status']='COMPLETE'
        save()
        return dict(status='COMPLETE',verifiers=config['verifiers'],run=str(output), **context)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=REPO/'configs/pipeline.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--cached-image-labels', type=Path, help='Reuse a local Image SFT ShareGPT JSON and its images; skips augmentation and API calls')
    parser.add_argument('--task-ids', nargs='+', type=int, help='Subset of IDs from the complete dataset tasks.json for the benchmark stages')
    parser.add_argument('--verifier', choices=['human', 'gemini', 'claude', 'kimi'], help='Select a single training recipe')
    parser.add_argument('--grpo-steps', '--grpo_steps', dest='grpo_steps', choices=[1,30,60,90], type=int)
    parser.add_argument('--profile-max-new-tokens', type=int)
    parser.add_argument('--profile-thinking-token-budget', type=int)
    args=parser.parse_args()
    config = load_config(args.config, cached_image_labels=args.cached_image_labels, task_ids=args.task_ids,
                         verifiers=[args.verifier] if args.verifier else None, grpo_steps=args.grpo_steps,
                         profile_max_new_tokens=args.profile_max_new_tokens,
                         profile_thinking_token_budget=args.profile_thinking_token_budget)
    print(json.dumps(run(config,args.output,execute=args.execute),indent=2))
