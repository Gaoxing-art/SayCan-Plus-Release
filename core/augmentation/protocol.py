"""Immutable input, code and configuration contracts for a new augmentation study."""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import tempfile
from core.preparation import staged_directory
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
VERSION = 'paper-ordinary-donor-eight-to-two-current-raw-v4'
MODEL_ARMS = ('gemini', 'claude', 'kimi')
ARMS = ('human', 'claude', 'gemini', 'kimi')


def validate_backend_fields(config):
    allowed = {'sam2_python', 'sam2_model_path', 'sam2_model_revision', 'sam2_device',
               'sam2_cpu_threads', 'flux_python', 'flux_model_path', 'flux_model_revision',
               'flux_steps', 'flux_guidance_scale', 'flux_ROI_size'}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError('Unknown backend configuration fields')


def validate_active_verifiers(value):
    if (not isinstance(value, list) or not value
            or any(not isinstance(arm, str) or arm not in ARMS for arm in value)
            or len(set(value)) != len(value)):
        raise ValueError('active_verifiers must be a nonempty distinct list of human/claude/gemini/kimi')
    return list(value)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(canonical(value) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def freeze(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError('Frozen artifact differs: ' + str(path))
    else:
        atomic(path, value)
    return value


def validate_config(config):
    required = {'schema_version', 'common', 'state_verifiers', 'decoding', 'seed',
                'pairing', 'backend', 'max_placement_attempts', 'only_state_verify_override', 'naming', 'version_name', 'active_verifiers'}
    if set(config) != required or type(config['schema_version']) is not int or config['schema_version'] != 1:
        raise ValueError('Unknown fresh configuration schema')
    if config['version_name'] != '全新版':
        raise ValueError('This configuration must declare the all-new edition')
    if config['only_state_verify_override'] is not True:
        raise ValueError('Only State-Verify may differ between arms')
    active = validate_active_verifiers(config['active_verifiers'])
    if (not isinstance(config['state_verifiers'], dict)
            or not set(config['state_verifiers']) <= set(MODEL_ARMS)
            or not set(active) - {'human'} <= set(config['state_verifiers'])):
        raise ValueError('State endpoint registry must cover the selected model verifiers only')
    for endpoint in [config['common'], *config['state_verifiers'].values()]:
        if not {'model', 'base_url_env', 'api_key_env'} <= set(endpoint) or set(endpoint) - {'model', 'base_url_env', 'api_key_env', 'returned_model_ids'}:
            raise ValueError('Endpoint accepts environment variable names, never literal credentials')
        if not all(isinstance(endpoint[k], str) and endpoint[k].strip() for k in ['model', 'base_url_env', 'api_key_env']):
            raise ValueError('Empty model or endpoint environment name')
        aliases = endpoint.get('returned_model_ids', [endpoint['model']])
        if not isinstance(aliases, list) or not aliases or any(not isinstance(x, str) or not x.strip() for x in aliases) or len(set(aliases)) != len(aliases):
            raise ValueError('Explicit returned model IDs must be a nonempty distinct string list')
        for key in ['base_url_env', 'api_key_env']:
            if not endpoint[key].replace('_', '').isalnum():
                raise ValueError('Invalid environment name')
    selected = [config['state_verifiers'][arm] for arm in active if arm != 'human']
    allowed = [set(e.get('returned_model_ids', [e['model']])) for e in selected]
    if any(selected[i]['base_url_env'] == selected[j]['base_url_env']
           and (selected[i]['model'] == selected[j]['model'] or allowed[i] & allowed[j])
           for i in range(len(selected)) for j in range(i)):
        raise ValueError('State verifiers on one endpoint must use distinct model IDs and return aliases')
    decoding = config['decoding']
    if set(decoding) != {'temperature', 'max_tokens'}:
        raise ValueError('One shared decoding configuration required')
    if (type(decoding['temperature']) not in (int, float)
            or not math.isfinite(decoding['temperature']) or decoding['temperature'] != 0
            or type(decoding['max_tokens']) is not int or decoding['max_tokens'] != 8192):
        raise ValueError('Original shared augmentation decoding is temperature zero and max_tokens 8192')
    if config['seed'] is not None and type(config['seed']) is not int:
        raise ValueError('Seed must be null (fresh run seed) or an explicit integer')
    if type(config['max_placement_attempts']) is not int or config['max_placement_attempts'] != 3:
        raise ValueError('Integer seed and exactly three maximum placement attempts required')
    naming = config['naming']
    expected = {'mode', 'python', 'model_path', 'model_revision', 'batch_size', 'max_new_tokens',
                'do_sample', 'temperature', 'top_p', 'enable_thinking'}
    if not isinstance(naming, dict) or set(naming) != expected or naming['mode'] != 'qwen27b_generate':
        raise ValueError('This workflow generates new Qwen27B names; frozen naming tables are not inputs')
    if any(not isinstance(naming[k], str) or not naming[k].strip() for k in ['python', 'model_path', 'model_revision']):
        raise ValueError('Local Qwen executable/model path and declared revision required')
    if type(naming['batch_size']) is not int or naming['batch_size'] < 4 or type(naming['max_new_tokens']) is not int or naming['max_new_tokens'] < 1:
        raise ValueError('Naming batch size at least four and positive token budget required')
    if type(naming['do_sample']) is not bool or naming['enable_thinking'] is not False:
        raise ValueError('Naming has explicit sampling and thinking disabled')
    if (type(naming['temperature']) not in (int, float) or not math.isfinite(naming['temperature']) or naming['temperature'] <= 0
            or type(naming['top_p']) not in (int, float) or not math.isfinite(naming['top_p']) or not 0 < naming['top_p'] <= 1):
        raise ValueError('Invalid declared naming sampling parameters')
    pairing = config['pairing']
    if set(pairing) != {'same_object_name', 'max_donors_per_target_category', 'selected_donors_per_target_category','scene_policy'}:
        raise ValueError('Undeclared candidate matching policy')
    if pairing['same_object_name'] is not True or pairing['scene_policy'] != 'original_kitchen_non_kitchen':
        raise ValueError('Fresh matching uses shared canonical nouns and original Train donors')
    if (type(pairing['max_donors_per_target_category']) is not int or pairing['max_donors_per_target_category']!=8
            or type(pairing['selected_donors_per_target_category']) is not int or pairing['selected_donors_per_target_category']!=2):
        raise ValueError('Original donor protocol draws at most eight and selects min(2,n)')
    validate_backend_fields(config['backend'])
    return config


def code_hashes():
    paths = list((ROOT / 'augmentation').rglob('*.py'))
    paths += [REPO / 'core/preparation.py', ROOT / 'evaluation/official_evaluator.py', REPO / 'tools/run_augmentation.py',
              REPO / 'tools/build_fresh_augmentation_dataset.py', REPO / 'data/prompts/systems.json']
    return {str(p.relative_to(REPO)): sha(p) for p in sorted(paths)}


def prepare(assets, tasks_path, config_path, output, *, benchmark_build, active_verifiers=None, benchmark_root=None, task_ids=None):
    from .candidates import build_candidates
    from .prompts import PROMPTS
    assets, output = Path(assets).resolve(), Path(output).resolve()
    tasks_path, config_path = Path(tasks_path).resolve(), Path(config_path).resolve()
    config = read(config_path)
    if active_verifiers is not None:
        config['active_verifiers'] = validate_active_verifiers(active_verifiers)
    config = validate_config(config)
    requested_seed = config['seed']
    if requested_seed is None:
        config['seed'] = secrets.randbits(32)
    run_id = secrets.token_hex(16)
    if output.exists():
        raise FileExistsError('Use a new study directory; historical runs are immutable')
    benchmark = Path(benchmark_root).resolve() if benchmark_root is not None else assets / 'data/benchmark'
    scene_path = tasks_path.parent / 'queries.csv'
    from .source_binding import canonical_ready, verified_source
    source = verified_source(benchmark_build, benchmark, tasks_path, task_ids)
    pool = build_candidates(benchmark, tasks_path, scene_path=scene_path, task_ids=task_ids)
    pool,canonical_source=canonical_ready(pool,benchmark_build,source)
    input_hashes = {}
    for key, value in pool['input_hashes'].items():
        if key == 'tasks_index':
            path = tasks_path
        elif key == 'query_scene_metadata':
            path = scene_path
        else:
            path = (benchmark / key).resolve()
            if not path.is_relative_to(benchmark):
                raise ValueError('Benchmark input escapes its root')
        input_hashes[str(path)] = value
    build=Path(canonical_source['path'])
    input_hashes.update({str(build/'manifest.json'):canonical_source['manifest_sha256'],
        str(build/'sft_targets.json'):canonical_source['targets_sha256']})
    core = dict(version=VERSION, run_id=run_id, seed_policy='fresh_per_run' if requested_seed is None else 'explicit_user_seed', config=config, prompts=PROMPTS, source_code=code_hashes(),
                inputs=input_hashes, pool_sha256=identity(pool), assets=str(assets),
                benchmark_root=str(benchmark), tasks_path=str(tasks_path),benchmark_build=canonical_source)
    manifest = dict(**core, protocol_hash=identity(core),
                    old_acceptance_inputs_used=False, historical_results_applicable=False)
    with staged_directory(output) as stage:
        atomic(stage / 'candidates.json', pool)
        atomic(stage / 'manifest.json', manifest)
        atomic(stage / 'status.json', dict(stage='PREPARED', active_verifiers=config['active_verifiers'], ready=len(pool['ready']), donors=len(pool['donors']),
                                          GPU_started=False, API_calls=0, naming_status='NOT_GENERATED'))
    return manifest


def verify(output, *, verify_inputs=True):
    output = Path(output).resolve()
    manifest = read(output / 'manifest.json')
    validate_config(manifest['config'])
    if type(manifest['config']['seed']) is not int or not isinstance(manifest.get('run_id'), str) or len(manifest['run_id']) != 32:
        raise ValueError('Prepared run needs its own run ID and resolved integer seed')
    core = {k: manifest[k] for k in ['version', 'run_id', 'seed_policy', 'config', 'prompts', 'source_code', 'inputs', 'pool_sha256', 'assets', 'benchmark_root', 'tasks_path','benchmark_build']}
    if manifest['version'] != VERSION or identity(core) != manifest['protocol_hash']:
        raise ValueError('Manifest integrity differs')
    if code_hashes() != manifest['source_code']:
        raise ValueError('Implementation changed; prepare a new study directory')
    if identity(read(output / 'candidates.json')) != manifest['pool_sha256']:
        raise ValueError('Raw candidate inventory changed')
    if verify_inputs:
        for path, digest in manifest['inputs'].items():
            if sha(path) != digest:
                raise ValueError('Original annotation/schema/split input changed: ' + path)
        from core.data_preparation.benchmark import verify_build
        build=Path(manifest['benchmark_build']['path'])
        verify_build(build)
        if (sha(build/'manifest.json')!=manifest['benchmark_build']['manifest_sha256']
                or sha(build/'sft_targets.json')!=manifest['benchmark_build']['targets_sha256']):
            raise ValueError('Current canonical benchmark source changed')
    return manifest
