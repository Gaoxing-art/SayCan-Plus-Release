"""New-run Qwen naming orchestration; imports only the Python standard library."""
from __future__ import annotations

from collections import Counter
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

SYSTEM = '''You are given an egocentric image with a target object indicated by a bounding box.

Identify the common object name inside the bounding box.

Return only the object name.

Do not describe the scene.
Do not describe the action.
Do not include attributes or states.

Examples:
knife
bowl
cup
pan
sponge'''
VERSION = 'all-new-qwen27b-generated-names-v1'
REPO = Path(__file__).resolve().parents[2]
EXPECTED_TEXT_CONFIG = dict(hidden_size=5120,intermediate_size=17408,num_hidden_layers=64,
                            num_attention_heads=24,num_key_value_heads=4)


class NamingRequired(RuntimeError):
    """This run has no complete naming receipt; no model is invoked implicitly."""


class NamingIncomplete(RuntimeError):
    """The worker did not complete; valid same-run partial records are retained."""


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate naming JSON key')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs)


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(canonical(value) + '\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def freeze(path, value):
    if Path(path).exists():
        if read(path) != value: raise ValueError('Naming artifact changed: ' + str(path))
    else: atomic(path, value)


def parse_name(raw):
    text = raw.strip()
    if not text: return None, 'empty_result'
    if not re.fullmatch(r"[A-Za-z]+(?:[-' ][A-Za-z]+)*", text) or len(text.split()) > 6 or len(text) > 80:
        return None, 'not_single_plain_english_object_name'
    name = text.lower()
    if name in {'ready','actionable','infeasible','none','null','unknown','object','n/a'}:
        return None, 'state_or_non_name'
    return name, ''


def validate_config(config):
    keys = {'mode','python','model_path','model_revision','batch_size','max_new_tokens',
            'do_sample','temperature','top_p','enable_thinking'}
    if not isinstance(config, dict) or set(config) != keys or config['mode'] != 'qwen27b_generate':
        raise ValueError('Naming must use new local Qwen generation, without a historical table/cache')
    for key in ['python','model_path','model_revision']:
        if not isinstance(config[key], str) or not config[key].strip(): raise ValueError('Missing naming ' + key)
    if type(config['batch_size']) is not int or config['batch_size'] < 4:
        raise ValueError('Configured Qwen naming batch_size must be at least four')
    if type(config['max_new_tokens']) is not int or config['max_new_tokens'] < 1:
        raise ValueError('Positive naming token limit required')
    if type(config['do_sample']) is not bool or config['enable_thinking'] is not False:
        raise ValueError('Explicit sampling flag and disabled thinking required')
    if any(type(config[k]) not in (int,float) or not math.isfinite(config[k]) for k in ['temperature','top_p']):
        raise ValueError('Finite naming sampling parameters required')
    if config['temperature'] <= 0 or not 0 < config['top_p'] <= 1:
        raise ValueError('Invalid naming sampling parameters')
    return config


def preflight(config):
    """Inspect local configs and file metadata; never read weight contents."""
    validate_config(config)
    python = Path(config['python']).expanduser().resolve()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError('Naming Python is not a local executable')
    root = Path(config['model_path']).expanduser().resolve()
    if not root.is_dir(): raise ValueError('Naming model must already exist locally')
    cfg = read(root / 'config.json')
    validate_model_config(cfg)
    index = next((root/n for n in ['model.safetensors.index.json','pytorch_model.bin.index.json'] if (root/n).is_file()), None)
    if index:
        mapping = read(index).get('weight_map')
        if not isinstance(mapping,dict) or not mapping: raise ValueError('Empty model weight index')
        names = sorted(set(mapping.values()))
    else:
        names = [n for n in ['model.safetensors','pytorch_model.bin'] if (root/n).is_file()]
    if not names: raise ValueError('Local naming model weights are missing')
    weights = []
    for name in names:
        p = Path(name)
        if p.is_absolute() or '..' in p.parts: raise ValueError('Weight index path escapes local model')
        file = root/p
        if not file.is_file() or file.stat().st_size < 1: raise ValueError('Local weight shard missing/empty')
        st = file.stat(); weights.append(dict(path=str(p),bytes=st.st_size,mtime_ns=st.st_mtime_ns))
    configs = {}
    for file in sorted(root.iterdir()):
        if file.is_file() and file.suffix.lower() in {'.json','.txt','.jinja','.jinja2'}:
            st=file.stat(); configs[file.name]=dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns,
                sha256=sha(file) if st.st_size <= 2*1024*1024 else None)
    st=python.stat()
    return dict(model_path=str(root),model_type='qwen3_5',declared_revision=config['model_revision'],
                validated_text_config=dict(EXPECTED_TEXT_CONFIG),
                configurations=configs,weight_file_metadata=weights,weights_content_hashed=False,
                identity_scope='Small configuration hashes and weight names/sizes/mtimes; not tensor identity',
                python=dict(path=str(python),bytes=st.st_size,mtime_ns=st.st_mtime_ns))


def validate_model_config(config):
    """Check the 27B architecture shape, without inspecting tensor contents."""
    if not isinstance(config,dict):
        config=config.to_dict()if hasattr(config,'to_dict')else vars(config)
    if config.get('model_type')!='qwen3_5' or (config.get('architectures')and 'Qwen3_5ForConditionalGeneration'not in config['architectures']):
        raise ValueError('Expected local qwen3_5 / Qwen3_5ForConditionalGeneration model')
    text=config.get('text_config',{})
    if not isinstance(text,dict):text=text.to_dict()if hasattr(text,'to_dict')else vars(text)
    if any(type(text.get(k))is not int or text.get(k)!=v for k,v in EXPECTED_TEXT_CONFIG.items()):
        raise ValueError('Expected Qwen27B text configuration dimensions; another model size is not accepted')


def _safe(run, path):
    p = Path(path)
    if p.is_symlink() or (run/'naming').is_symlink() or not p.resolve().is_relative_to(run):
        raise ValueError('Naming artifacts must stay inside this run without symlinks')
    return p


def _inputs(run, rows):
    result=[]; seen=set()
    for row in rows:
        if not isinstance(row['id'],str) or not row['id'] or row['id'] in seen:
            raise ValueError('Unique raw candidate IDs required')
        seen.add(row['id'])
        if row.get('object_name') is not None or row.get('split') != 'train':
            raise ValueError('Naming takes unnamed original Train candidates only')
        relative=Path(row['source_image_relative'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[:2] != ('media','frames'):
            raise ValueError('Only fresh original-frame paths may be named')
        expected=_safe(run,run/relative)
        if Path(row['image_path']).resolve()!=expected.resolve() or not expected.is_file() or sha(expected)!=row['image_sha256']:
            raise ValueError('Raw naming source image binding/hash changed')
        box=row['bbox_norm1000']
        if (not isinstance(box,list) or len(box)!=4 or any(type(v)not in(int,float) or not math.isfinite(v) or not 0<=v<=1000 for v in box)
                or not box[0]<box[2] or not box[1]<box[3]): raise ValueError('Original normalized bbox required')
        item=copy.deepcopy(row); item['input_sha256']=digest(row); result.append(item)
    return result


def _spec(run,manifest,rows):
    config=validate_config(manifest['config']['naming'])
    if not re.fullmatch('[0-9a-f]{32}',manifest.get('run_id','')) or not manifest.get('protocol_hash'):
        raise ValueError('A new frozen run identity is required')
    source=preflight(config)
    config=dict(config,python=source['python']['path'],model_path=source['model_path'])
    inputs=_inputs(run,rows)
    contract=dict(version=VERSION,run=str(run),run_id=manifest['run_id'],protocol_hash=manifest['protocol_hash'],
        inputs={r['id']:r['input_sha256'] for r in inputs},config=config,model_source=source,
        seed=manifest['config'].get('seed'),prompt=SYSTEM,
        scripts={n:sha(Path(__file__).with_name(n)) for n in ['naming.py','naming_worker.py']})
    return dict(schema_version=1,run=str(run),contract=contract,contract_hash=digest(contract),
                output_dir=str(run/'naming'),records_dir=str(run/'naming/records'),config=config,
                seed=manifest['config'].get('seed'),rows=inputs)


def _record_path(spec,row):
    run=Path(spec['run']).resolve()
    return _safe(run,Path(spec['records_dir'])/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json'))


def _check_result(spec,row,record):
    keys={'id','input_sha256','contract_hash','status','object_name','raw_response','generated_tokens','length_cap_hit','eos_found','error'}
    if (not isinstance(record,dict) or set(record)!=keys or record['id']!=row['id'] or record['input_sha256']!=row['input_sha256']
            or record['contract_hash']!=spec['contract_hash']): raise ValueError('Naming result identity/schema differs')
    if (record['status']not in{'success','invalid','error'} or not isinstance(record['raw_response'],str)
            or type(record['generated_tokens'])is not int or record['generated_tokens']<0
            or type(record['length_cap_hit'])is not bool or type(record['eos_found'])is not bool or not isinstance(record['error'],str)):
        raise ValueError('Invalid per-candidate naming outcome')
    noun,reason=parse_name(record['raw_response'])
    if record['status']=='success':
        if (noun is None or record['object_name']!=noun or record['length_cap_hit'] or not record['eos_found']
                or record['error'] or not 1<=record['generated_tokens']<=spec['config']['max_new_tokens']):
            raise ValueError('Success contradicts generated response/EOS/token limit')
    elif record['object_name']is not None or not record['error']:
        raise ValueError('Invalid/error naming rows cannot receive a noun')
    return record


def write_result(spec,row,result):
    """Worker/test seam: atomically save one complete new-run outcome exactly once."""
    record=dict(result,id=row['id'],input_sha256=row['input_sha256'],contract_hash=spec['contract_hash'])
    _check_result(spec,row,record)
    path=_record_path(spec,row)
    freeze(path,record)
    return record


def collect_results(spec):
    result=[];expected={_record_path(spec,row).name for row in spec['rows']}
    folder=_safe(Path(spec['run']).resolve(),Path(spec['records_dir']))
    if folder.exists() and any(p.name not in expected or p.is_symlink() for p in folder.iterdir()):
        raise ValueError('Foreign or historical naming records found')
    for row in spec['rows']:
        path=_record_path(spec,row)
        if path.exists(): result.append(_check_result(spec,row,read(path)))
    return result


def _bound(spec,rows,results):
    byid={r['id']:r for r in results};named=[];excluded=[]
    for row in rows:
        result=byid[row['id']]
        if result['status']=='success':
            item=copy.deepcopy(row);item['object_name']=result['object_name']
            item['naming_provenance']=dict(mode='new_run_qwen27b_generation',run_id=spec['contract']['run_id'],
                contract_hash=spec['contract_hash'],result_sha256=digest(result),
                model_source_sha256=digest(spec['contract']['model_source']),
                model_revision=spec['config']['model_revision'],old_names_reused=False,
                old_frame_or_bbox_reused=False)
            named.append(item)
        else: excluded.append(dict(id=row['id'],category=row['category'],stage='qwen_naming',
                                   status=result['status'],reason=result['error'],result_sha256=digest(result)))
    return named,excluded


def _no_infrastructure_errors(spec,results):
    if any(r['status']=='error'for r in results):
        atomic(Path(spec['output_dir'])/'status.json',dict(status='BLOCKED_INFRASTRUCTURE_ERROR',
            completed=len(results),total=len(spec['rows']),automatic_retries=0,
            reason='Worker errors require investigation and a new run; never ordinary data exclusions'))
        raise NamingIncomplete('Naming infrastructure errors block this run; no automatic retry or data exclusion')


def load_names(output,manifest,rows):
    run=Path(output).resolve();receipt_path=_safe(run,run/'naming/receipt.json')
    if not receipt_path.is_file():
        path=_safe(run,run/'naming/spec.json')
        if path.is_file():
            spec=_spec(run,manifest,rows)
            if read(path)!=spec:raise ValueError('Naming source/config/run contract changed')
            _no_infrastructure_errors(spec,collect_results(spec))
        raise NamingRequired('This run needs a completed new Qwen naming stage')
    spec=_spec(run,manifest,rows)
    if read(_safe(run,run/'naming/spec.json'))!=spec: raise ValueError('Naming source/config/run contract changed')
    results=collect_results(spec)
    _no_infrastructure_errors(spec,results)
    if len(results)!=len(rows): raise NamingIncomplete('Complete naming receipt has missing outcomes')
    expected=dict(status='COMPLETE',contract_hash=spec['contract_hash'],run_id=manifest['run_id'],
        run=str(run),results_sha256=digest(results),records={r['id']:sha(_record_path(spec,r)) for r in spec['rows']},
        counts=dict(sorted(Counter(r['status']for r in results).items())))
    if read(receipt_path)!=expected: raise ValueError('Naming receipt or output records changed')
    if read(_safe(run,run/'naming/results.json'))!=results: raise ValueError('Naming result aggregate changed')
    return _bound(spec,rows,results)


def clean_environment(environment,run,gpu):
    result={}
    secret=re.compile(r'TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|API.?KEY|ACCESS.?KEY|KEY.?FILE|PRIVATE.?KEY|BEARER|SERVICE.?ACCOUNT',re.I)
    for key,value in environment.items():
        if secret.search(key) or key.startswith(('GR_','OPENAI_','ANTHROPIC_','KIMI_','GEMINI_')):continue
        if re.search(r'hf_[A-Za-z0-9]{24,}|sk-[A-Za-z0-9]{20,}|://[^/@\s]+:[^/@\s]+@',value):continue
        result[key]=value
    result.update(CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HOME=str(run/'naming/offline_hf'),
        PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
    return result


def generate_names(output,manifest,rows,execute=False,gpu='0'):
    run=Path(output).resolve()
    if (run/'naming/receipt.json').exists():return load_names(run,manifest,rows)
    if execute is not True:return load_names(run,manifest,rows)
    if not isinstance(gpu,str) or not re.fullmatch(r'\d+',gpu):raise ValueError('Exactly one visible GPU must be selected')
    folder=_safe(run,run/'naming');folder.mkdir(exist_ok=True)
    with (folder/'controller.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/'receipt.json').exists():return load_names(run,manifest,rows)
        spec=_spec(run,manifest,rows);spec_path=_safe(run,folder/'spec.json');freeze(spec_path,spec)
        existing=collect_results(spec)
        _no_infrastructure_errors(spec,existing)
        if len(existing)<len(rows):
            atomic(folder/'status.json',dict(status='WORKER_REQUESTED',completed=len(existing),total=len(rows),
                                            GPU_execution_requested=True,run_id=manifest['run_id']))
            try:
                subprocess.run([spec['contract']['model_source']['python']['path'],'-B','-m',
                    'core.augmentation.naming_worker','--spec',str(spec_path)],check=True,cwd=REPO,
                    env=clean_environment(os.environ,run,gpu))
            except Exception as exc:
                partial=collect_results(spec)
                atomic(folder/'status.json',dict(status='INCOMPLETE',completed=len(partial),total=len(rows),
                    error_type=type(exc).__name__,GPU_completion_claimed=False,run_id=manifest['run_id']))
                raise NamingIncomplete('Qwen worker stopped; complete same-run partial rows retained')from exc
        results=collect_results(spec)
        _no_infrastructure_errors(spec,results)
        if len(results)!=len(rows):
            atomic(folder/'status.json',dict(status='INCOMPLETE',completed=len(results),total=len(rows)))
            raise NamingIncomplete('Qwen worker returned without every outcome; not complete')
        if read(spec_path)!=spec or _spec(run,manifest,rows)!=spec:
            raise NamingIncomplete('Naming source/config/run changed while the worker was running; not complete')
        freeze(folder/'results.json',results)
        freeze(folder/'receipt.json',dict(status='COMPLETE',contract_hash=spec['contract_hash'],run_id=manifest['run_id'],
            run=str(run),results_sha256=digest(results),records={r['id']:sha(_record_path(spec,r))for r in spec['rows']},
            counts=dict(sorted(Counter(r['status']for r in results).items()))))
        atomic(folder/'status.json',dict(status='COMPLETE',completed=len(results),total=len(rows),
            counts=dict(sorted(Counter(r['status']for r in results).items())),old_names_reused=False))
        return load_names(run,manifest,rows)
