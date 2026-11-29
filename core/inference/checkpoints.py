"""CPU checks for matched dual adapters and committed GRPO inference weights."""
import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_inference_parents(model, frame_adapter, image_adapter, grpo_job=None, *, all_checkpoint_files=False):
    from core.grpo.preparation import matched_parents, verify_job
    model, frame_adapter, image_adapter = map(lambda p: Path(p).resolve(), [model, frame_adapter, image_adapter])
    if (frame_adapter / 'SAYCAN_STAGE.json').is_file():
        if grpo_job is not None:
            raise ValueError('GRPO inference requires the trained GRPO actor adapter')
        matched_parents(frame_adapter, image_adapter, model)
        return dict(stage='frame_sft2', frame_adapter_sha256=sha(frame_adapter/'adapter_model.safetensors'),
                    image_adapter_sha256=sha(image_adapter/'adapter_model.safetensors'))
    if grpo_job is None:
        raise ValueError('Supply --grpo-job to verify the committed actor and matched image parent')
    job = verify_job(grpo_job)
    checkpoint = frame_adapter.parent.parent
    if (frame_adapter != checkpoint/'actor/lora_adapter'
            or checkpoint.parent != Path(job['output_dir']).resolve()
            or image_adapter != Path(job['image_adapter']).resolve()
            or model != Path(job['base_model']).resolve()):
        raise ValueError('Inference paths differ from the prepared GRPO run')
    proof = json.loads((checkpoint/'COMMITTED.json').read_text())
    expected = dict(status='PASS', stage='frame_GRPO', world_size=job['world_size'],
        initial_adapter_sha256=job['initial_adapter_sha256'],
        image_parent_sha256=job['frozen_image_adapter_sha256'],
        base_model_config_sha256=job['base_model_config_sha256'],
        selection_receipt_sha256=job['selection_receipt_sha256'],
        source_pool_sha256=job['source_pool_sha256'], train_sha256=job['train_sha256'],
        protocol_sha256=job['protocol_sha256'], native_save_reload_passed_all_ranks=True,
        group_size=4, prompt_batch=8, response_batch=32, code_lock=job['code_lock'])
    if any(proof.get(k) != value for k,value in expected.items()):
        raise ValueError('Committed GRPO checkpoint belongs to different data/parents/runtime')
    if proof.get('step') not in job['save_steps'] or checkpoint.name != 'global_step_'+str(proof['step']):
        raise ValueError('Not a configured complete GRPO checkpoint')
    required = ['actor/lora_adapter/adapter_model.safetensors','actor/lora_adapter/adapter_config.json']
    if all_checkpoint_files:
        required += ['TRAINING_STATE.json','dataloader.pt']
        required += [f'actor/{stem}_world_size_{job["world_size"]}_rank_{rank}.pt'
                     for rank in range(job['world_size']) for stem in ['model','optim','extra_state']]
        required = list(set(required) | set(proof['file_sha256']))
    for relative in required:
        p = Path(relative)
        if p.is_absolute() or '..' in p.parts or sha(checkpoint/p) != proof['file_sha256'].get(relative):
            raise ValueError('Committed checkpoint file changed: '+relative)
    if sha(frame_adapter/'adapter_model.safetensors') != proof['adapter_sha256']:
        raise ValueError('Committed actor adapter changed')
    return dict(stage='frame_GRPO', step=proof['step'], checkpoint=str(checkpoint),
        committed_sha256=sha(checkpoint/'COMMITTED.json'), frame_adapter_sha256=proof['adapter_sha256'],
        image_adapter_sha256=job['frozen_image_adapter_sha256'],
        optimizer_RNG_shards_rehashed=all_checkpoint_files)


def verify_inference_inputs(inputs_path, benchmark_build, *, limit=None):
    from core.inference.dual_adapter import selected_rows
    from core.data_preparation.benchmark import verify_build
    root = Path(benchmark_build).resolve()
    verify_build(root)
    inputs_path = Path(inputs_path).resolve()
    allowed = {root/'inference'/(split+'_'+mode+'.json')
               for split in ['train','val','test'] for mode in ['positive','all']}
    if inputs_path not in allowed:
        raise ValueError('Inference input must be a GT-free export from this benchmark build')
    receipt = json.loads((root/'materialized.json').read_text())
    if (receipt.get('status') != 'COMPLETE'
            or receipt.get('build_manifest_sha256') != sha(root/'manifest.json')):
        raise ValueError('Complete matching video-decode receipt required')
    source_rows = json.loads(inputs_path.read_text())
    rows = selected_rows(source_rows, limit)
    expected_paths = {f['path'] for row in rows for f in row['manifest']['frames']}
    for path in expected_paths:
        if sha(path) != receipt['frames'].get(path):
            raise ValueError('Inference frame changed since this run decoded it: '+path)
    return dict(benchmark_manifest_sha256=sha(root/'manifest.json'),
                materialization_receipt_sha256=sha(root/'materialized.json'),
                inference_inputs_sha256=sha(inputs_path), supplied_frames=len(expected_paths),
                source_records=len(source_rows), selected_records=len(rows), limit=limit)
