"""CPU-only preparation of current-run Frame-SFT2 → GRPO jobs."""
from __future__ import annotations
import copy
import json
from core.preparation import staged_directory
from pathlib import Path
from core.grpo.native.common import canonical, read, sha, atomic
from core.grpo.native.protocol import validate_row, gt_ids

REPO = Path(__file__).resolve().parents[2]
METHODS = ('ReFiD', 'GRPO')  # Native identifier retained for checkpoint compatibility.
TARGETS = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}


def valid_lora_targets(targets, layer_count):
    if not isinstance(targets, (list, set, tuple)) or not all(isinstance(t, str) for t in targets):
        return False
    names = set(targets)
    if names == TARGETS:
        return True
    if type(layer_count) is not int or layer_count <= 0:
        return False
    # LLaMA-Factory can serialize every language module explicitly for VLMs.
    expected = {
        f'model.language_model.layers.{layer}.{block}.{leaf}'
        for layer in range(layer_count)
        for block, leaves in [('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                              ('mlp', ('gate_proj', 'up_proj', 'down_proj'))]
        for leaf in leaves
    }
    return names == expected


def checkpoint_steps(max_steps):
    if type(max_steps) is int:
        if max_steps == 1:
            return [1]
        if max_steps in (30, 60, 90):
            return list(range(30, max_steps + 1, 30))
    raise ValueError('Choose one smoke update or a 30/60/90-update training run')


def adapter_identity(folder, stage, model_config_sha, layer_count):
    folder = Path(folder).resolve()
    proof = read(folder / 'SAYCAN_STAGE.json')
    if (proof.get('stage') != stage or proof.get('completed') is not True
            or type(proof.get('step')) is not int or type(proof.get('expected_updates')) is not int or proof['step'] <= 0
            or proof['step'] != proof.get('expected_updates')
            or proof.get('native_assistant_CE') is not True):
        raise ValueError('A completed, audited current-run ' + stage + ' checkpoint is required')
    for name in ['adapter_model.safetensors', 'adapter_config.json']:
        if not (folder / name).is_file() or not (folder / name).stat().st_size:
            raise FileNotFoundError(folder / name)
    if proof.get('adapter_sha256') != sha(folder / 'adapter_model.safetensors'):
        raise ValueError('SFT adapter identity changed')
    if proof.get('base_model_config_sha256') != model_config_sha:
        raise ValueError('SFT and GRPO base-model config identities differ')
    config = read(folder / 'adapter_config.json')
    if (config.get('r') != 16 or config.get('lora_alpha') != 32
            or config.get('lora_dropout') != 0 or not valid_lora_targets(config.get('target_modules'), layer_count)
            or config.get('bias', 'none') != 'none'):
        raise ValueError('Native GRPO requires the matched language-only rank16/alpha32 SFT recipe')
    return proof


def matched_parents(frame, image, model):
    model_config = read(Path(model) / 'config.json')
    if model_config.get('model_type') != 'qwen3_vl':
        raise ValueError('GRPO uses the Qwen3-VL dual-SFT backbone, separate from Qwen27B naming')
    config_sha = sha(Path(model) / 'config.json')
    layer_count = model_config.get('text_config', {}).get('num_hidden_layers')
    frame_proof = adapter_identity(frame, 'frame_sft2', config_sha, layer_count)
    image_proof = adapter_identity(image, 'image_sft1', config_sha, layer_count)
    if (not isinstance(frame_proof.get('version'), str) or not frame_proof['version']
            or frame_proof['version'] != image_proof.get('version')
            or frame_proof.get('image_parent_sha256') != image_proof['adapter_sha256']):
        raise ValueError('Frame SFT2 and fixed Image SFT1 must be the exact matched run pair')
    return frame_proof, image_proof, config_sha


def load_pool(dataset, frame_adapter_sha256, supplied=None):
    from core.data_preparation.benchmark import verify_build
    from core.data_preparation.difficulty import verify_selection
    dataset = Path(dataset).resolve()
    receipt_path = Path(supplied).resolve() if supplied else dataset.parent / 'selection.json'
    if receipt_path != dataset.parent / 'selection.json' or dataset.name != 'train.jsonl':
        raise ValueError('Use the current-run difficulty selection train.jsonl and its selection.json')
    selection = verify_selection(dataset.parent)
    if selection.get('frame_adapter_sha256') != frame_adapter_sha256:
        raise ValueError('Difficulty profiling used a different Frame SFT2 adapter')
    if selection.get('selected_file_sha256') != sha(dataset):
        raise ValueError('Selected Train pool identity differs')
    build = Path(selection['source_build']).resolve()
    verify_build(build)
    if selection.get('source_build_manifest_sha256') != sha(build / 'manifest.json'):
        raise ValueError('Selection belongs to a different raw build')
    materialized = read(build / 'materialized.json')
    if (materialized.get('status') != 'COMPLETE'
            or materialized.get('build_manifest_sha256') != sha(build / 'manifest.json')):
        raise ValueError('Materialize this raw build before preparing GRPO')
    raw = {row['record_id']: row for row in
           [json.loads(line) for line in (build / 'grpo_train.jsonl').read_text().splitlines() if line.strip()]}
    selected_rows = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    if len(selected_rows) < 8:
        raise ValueError('At least 8 newly selected Train windows are required per update')
    if len(selected_rows) != selection.get('selected_records'):
        raise ValueError('Difficulty-selection count differs')
    ids = [row['record_id'] for row in selected_rows]
    if len(ids) != len(set(ids)) or ids != selection.get('selected_record_ids'):
        raise ValueError('Difficulty-selection identifiers differ')
    data, media = [], {}
    for row in selected_rows:
        rid = row['record_id']
        if rid not in raw or row != raw[rid]:
            raise ValueError('Selected row differs from this run raw Train candidate')
        bundle, messages, pairs = validate_row(row)
        if not 1 <= len(row['images']) <= 32 or not 0 < len(gt_ids(bundle)) < len(row['images']):
            raise ValueError('GRPO needs a reachable Train window with at least one incorrect frame')
        image_parts = [part['image'] for part in messages[1]['content'] if part['type'] == 'image']
        if image_parts != row['images']:
            raise ValueError('Prompt/image path ordering differs')
        for image in row['images']:
            path = Path(image).resolve()
            if not path.is_relative_to(build / 'media/frames') or not path.is_file():
                raise FileNotFoundError('Expected a decoded frame from this raw build: ' + str(path))
            actual = sha(path)
            if materialized['frames'].get(str(path)) != actual:
                raise ValueError('Unreceipted or changed raw frame')
            media[str(path)] = actual
        data.append(copy.deepcopy(row))
    return data, receipt_path, build, media


def _runtime_files(vendor):
    paths = list((REPO / 'core/grpo').rglob('*.py'))
    paths += [REPO / 'core/preparation.py', REPO / 'tools/train_grpo.py', REPO / 'core/inference/frame_contract.py']
    paths += list((REPO / 'configs/grpo').glob('*.json'))
    paths += list((Path(vendor) / 'verl').rglob('*.py'))
    paths += [p for p in [Path(vendor) / 'pyproject.toml', Path(vendor) / 'LICENSE'] if p.is_file()]
    return {str(p.resolve()): sha(p) for p in sorted(set(paths))}


def prepare(args):
    output, model = args.output.resolve(), args.model.resolve()
    if output.exists():
        raise FileExistsError('Use a new GRPO output directory: ' + str(output))
    method = 'ReFiD' if args.method == 'ReFiD-GRPO' else args.method
    if method not in METHODS or args.world_size not in (4, 8):
        raise ValueError('Supported recipes: ReFiD-GRPO/GRPO on 4 or 8 GPUs')
    save_steps = checkpoint_steps(args.max_steps)
    if type(args.experience_micro_batch) is not int or args.experience_micro_batch not in (2, 4, 8):
        raise ValueError('Choose actor/reference experience microbatch between 2 and 8')
    if type(args.seed) is not int or not 0 <= args.seed < 2**31:
        raise ValueError('seed must be a nonnegative 31-bit integer')
    frame, image = args.frame_adapter.resolve(), args.image_adapter.resolve()
    fp, ip, base_config_sha = matched_parents(frame, image, model)
    data, selection, build, media = load_pool(args.dataset, fp['adapter_sha256'], getattr(args, 'selection', None))
    if fp.get('source_sha256') != sha(build / 'frame_sft_train.json'):
        raise ValueError('Frame SFT2 was not trained on this raw build')
    vendor = args.assets.resolve() / 'vendor/EasyR1'
    for path in ['verl/workers/fsdp_workers.py', 'verl/workers/actor/dp_actor.py',
                 'verl/workers/rollout/vllm_rollout_spmd.py', 'verl/models/transformers/qwen3_vl.py']:
        if not (vendor / path).is_file():
            raise FileNotFoundError('Install the released modified EasyR1 vendor: ' + str(vendor / path))
    cfg_source = REPO / 'configs/grpo' / (method + '.json')
    cfg = read(cfg_source)
    cfg['data']['seed'] = args.seed
    cfg['data']['rollout_batch_size'] = 8
    cfg['data']['train_files'] = cfg['data']['val_files'] = str(output / 'data/train.jsonl')
    actor = cfg['worker']['actor']
    actor.update(global_batch_size=8, micro_batch_size_per_device_for_update=4,
                 micro_batch_size_per_device_for_experience=args.experience_micro_batch)
    actor['model'].update(model_path=str(model), tokenizer_path=str(model))
    actor['model']['lora'].update(initial_adapter_path=str(frame), reference_adapter_path=str(frame))
    cfg['worker']['ref']['micro_batch_size_per_device_for_experience'] = args.experience_micro_batch
    cfg['worker']['rollout'].update(n=4, seed=args.seed)
    cfg['worker']['reward']['reward_function'] = str(REPO / 'core/grpo/native/frame_reward.py') + ':compute_score'
    cfg['trainer'].update(n_gpus_per_node=args.world_size, max_steps=args.max_steps,
        total_epochs=max(2, args.max_steps), experiment_name='ReFiD-GRPO' if method == 'ReFiD' else 'GRPO',
        save_checkpoint_path=str(output / 'outputs'), save_freq=-1, val_freq=-1,
        val_before_train=False, load_checkpoint_path=None, find_last_checkpoint=False)
    variant = 'C' if method == 'ReFiD' else 'A'
    runtime = _runtime_files(vendor)
    manifest = dict(schema_version=2, method=method, run_name='ReFiD-GRPO' if method == 'ReFiD' else 'GRPO',
        paper_method='ReFiD-GRPO' if method == 'ReFiD' else 'GRPO',
        parent_data_version=fp['version'], mode='one_update_smoke' if args.max_steps == 1 else 'all_new_method_reproduction',
        new_run_has_no_claimed_paper_score=True, variant=variant,
        aux_weight=.02 if variant == 'C' else 0., correction_eta=.02 if variant == 'C' else 0., lr=1e-6,
        seed=args.seed, max_steps=args.max_steps, start_step=0, world_size=args.world_size,
        group_size=4, prompt_batch=8, response_batch=32, original_root_denominator=32,
        correction_denominator=8, update_micro_batch_per_device=4,
        experience_micro_batch_per_device=args.experience_micro_batch,
        optimize_original_only=True, second_policy_rows=0,
        train_file=str(output / 'data/train.jsonl'), records=len(data),
        source_pool=str(args.dataset.resolve()), source_pool_sha256=sha(args.dataset),
        selection_receipt=str(selection), selection_receipt_sha256=sha(selection),
        raw_build=str(build), raw_build_manifest_sha256=sha(build / 'manifest.json'),
        materialized_receipt=str(build / 'materialized.json'), materialized_receipt_sha256=sha(build / 'materialized.json'),
        frame_stage_receipt_sha256=sha(frame / 'SAYCAN_STAGE.json'),
        image_stage_receipt_sha256=sha(image / 'SAYCAN_STAGE.json'),
        frame_adapter_config_sha256=sha(frame / 'adapter_config.json'),
        image_adapter_config_sha256=sha(image / 'adapter_config.json'),
        base_model_config_sha256=base_config_sha,
        media_sha256=media, output_dir=str(output / 'outputs'), report_dir=str(output / 'reports'),
        run_root=str(output), vendor=str(vendor), base_model=str(model),
        frame_adapter=str(frame), image_adapter=str(image),
        initial_adapter_sha256=fp['adapter_sha256'], reference_adapter_sha256=fp['adapter_sha256'],
        frozen_image_adapter_sha256=ip['adapter_sha256'],
        parent_receipt_sha256={str(p / 'SAYCAN_STAGE.json'): sha(p / 'SAYCAN_STAGE.json') for p in [frame, image]},
        adapter_config_sha256={str(p / 'adapter_config.json'): sha(p / 'adapter_config.json') for p in [frame, image]},
        resume_path=None, save_steps=save_steps,
        save_buffer_seconds=300, deadline=1e20, blocked_interventions=[],
        credit_rule='original_grpo_plus_answer_only_correction_return_v1' if variant == 'C' else 'first_grpo',
        protocol_sha256=sha(REPO / 'core/grpo/native/protocol.py'),
        code_lock=runtime, runtime_files=runtime, GPU_work=False,
        base_weight_content_hashed=False, model_identity_scope='config and adapter bytes; backbone weight contents not hashed')
    manifest['protocol_sha256'] = canonical({k: manifest[k] for k in
        ['method', 'variant', 'group_size', 'prompt_batch', 'response_batch', 'original_root_denominator',
         'correction_denominator', 'aux_weight', 'update_micro_batch_per_device']})
    manifest['control_file'] = str(output / 'control.json')
    with staged_directory(output) as stage:
        train = stage / 'data/train.jsonl'
        train.parent.mkdir(parents=True)
        train.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            + '\n' for row in data))
        manifest['train_sha256'] = sha(train)
        atomic(stage / 'config.json', cfg)
        manifest['config_sha256'] = sha(stage / 'config.json')
        atomic(stage / 'job.json', manifest)
        (stage / 'job.sha256').write_text(sha(stage / 'job.json') + '\n')
    verify_job(output / 'job.json')
    return output / 'job.json'



def verify_job(jobfile):
    jobfile = Path(jobfile).resolve()
    if sha(jobfile) != jobfile.with_suffix('.sha256').read_text().strip():
        raise ValueError('GRPO job metadata changed')
    m = read(jobfile)
    if (m.get('schema_version') != 2 or m.get('method') not in METHODS
            or m['world_size'] not in (4, 8) or m['group_size'] != 4
            or m['prompt_batch'] != 8 or m['response_batch'] != 32
            or m['original_root_denominator'] != 32 or m['correction_denominator'] != 8
            or m['update_micro_batch_per_device'] != 4
            or m['save_steps'] != checkpoint_steps(m['max_steps'])):
        raise ValueError('Unknown GRPO protocol or changed scientific batch')
    variant = 'C' if m['method'] == 'ReFiD' else 'A'
    if m['variant'] != variant or m['aux_weight'] != (.02 if variant == 'C' else 0.):
        raise ValueError('GRPO method/loss differs')
    fp, ip, base_config_sha = matched_parents(m['frame_adapter'], m['image_adapter'], m['base_model'])
    if (fp['adapter_sha256'] != m['initial_adapter_sha256']
            or ip['adapter_sha256'] != m['frozen_image_adapter_sha256']
            or m['reference_adapter_sha256'] != fp['adapter_sha256']
            or base_config_sha != m['base_model_config_sha256']):
        raise ValueError('Matched SFT initialization changed')
    for path, digest in m['runtime_files'].items():
        if sha(path) != digest:
            raise ValueError('Prepared GRPO runtime changed: ' + path)
    if set(m['runtime_files']) != set(_runtime_files(Path(m['vendor']))):
        raise ValueError('GRPO source closure changed')
    directory = jobfile.parent
    checks = {directory / 'config.json': m['config_sha256'], Path(m['train_file']): m['train_sha256'],
        Path(m['source_pool']): m['source_pool_sha256'], Path(m['selection_receipt']): m['selection_receipt_sha256'],
        Path(m['raw_build']) / 'manifest.json': m['raw_build_manifest_sha256'],
        Path(m['materialized_receipt']): m['materialized_receipt_sha256'],
        Path(m['frame_adapter']) / 'SAYCAN_STAGE.json': m['frame_stage_receipt_sha256'],
        Path(m['frame_adapter']) / 'adapter_config.json': m['frame_adapter_config_sha256'],
        Path(m['image_adapter']) / 'SAYCAN_STAGE.json': m['image_stage_receipt_sha256'],
        Path(m['image_adapter']) / 'adapter_config.json': m['image_adapter_config_sha256']}
    for path, digest in {**checks, **m['media_sha256']}.items():
        if sha(path) != digest:
            raise ValueError('GRPO data/config/receipt changed: ' + str(path))
    selected, _, build, _ = load_pool(m['source_pool'], m['initial_adapter_sha256'], m['selection_receipt'])
    if (selected != [json.loads(line) for line in Path(m['train_file']).read_text().splitlines() if line.strip()]
            or len(selected) != m['records'] or fp.get('source_sha256') != sha(build / 'frame_sft_train.json')):
        raise ValueError('Prepared pool or SFT2 differs from this raw run')
    return m



def begin_execution(jobfile):
    """Claim one fresh run without silently overwriting a previous training attempt."""
    import os
    import time
    jobfile = Path(jobfile).resolve()
    manifest = verify_job(jobfile)
    marker = jobfile.parent / 'EXECUTION_REQUESTED.json'
    try:
        with marker.open('x') as stream:
            json.dump(dict(status='EXECUTION_REQUESTED', job_sha256=sha(jobfile),
                requested_at=time.time(), pid=os.getpid(), GPU_started_unverified=True), stream, indent=2)
            stream.write('\n')
    except FileExistsError as exc:
        raise FileExistsError('This prepared GRPO job already has an execution attempt; automatic resume is not enabled. Preserve its checkpoints/logs and prepare a distinct job directory.') from exc
    return manifest
