"""Export verified training artifacts as relocatable PEFT inference weights."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from core.inference.checkpoints import sha
from core.preparation import staged_directory

REPO = Path(__file__).resolve().parents[2]
BASE_ID = 'Qwen/Qwen3-VL-8B-Thinking'
WEIGHTS = 'adapter_model.safetensors'
CONFIG = 'adapter_config.json'
ADAPTER_FILES = {f'{name}/{file}' for name in ('frame', 'image') for file in (WEIGHTS, CONFIG)}
BASE_FILES = {'config.json', 'generation_config.json', 'preprocessor_config.json',
              'video_preprocessor_config.json', 'processor_config.json',
              'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt',
              'added_tokens.json', 'special_tokens_map.json', 'model.safetensors.index.json',
              'chat_template.json', 'chat_template.jinja', 'tokenizer.model'}


def base_files(model):
    """Hash loader inputs, including every shard referenced by the model index."""
    model = Path(model)
    files = {p.name for p in model.iterdir() if p.is_file() and
             (p.name in BASE_FILES or p.suffix == '.py' or p.match('model*.safetensors'))}
    if (model / 'chat_templates').is_dir():
        files.update(p.relative_to(model).as_posix() for p in (model / 'chat_templates').glob('*.jinja'))
    index = 'model.safetensors.index.json'
    if index in files:
        weights = set(json.loads((model / index).read_text())['weight_map'].values())
    else:
        weights = {'model.safetensors'}
    if not weights or not weights <= files or any(not w.endswith('.safetensors') for w in weights):
        raise ValueError('Missing or unexpected safetensors weights for the local backbone')
    if 'config.json' not in files:
        raise ValueError('Missing backbone config.json')
    return {name: sha(model / name) for name in sorted(files)}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def portable_config(source, expected_hash):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError('Source adapter config changed since verification')
    config = json.loads(data)
    config['base_model_name_or_path'] = BASE_ID

    def check(value):
        if isinstance(value, str) and (Path(value).is_absolute() or value.startswith('~/')):
            raise ValueError('Adapter configuration contains another machine-specific path')
        if isinstance(value, (list, dict)):
            for item in value if isinstance(value, list) else value.values():
                check(item)

    check(config)
    return json_bytes(config)


def verified_source(job, model, frame, image, source_repo):
    # Original receipts lock the checkout by absolute path AND file contents.
    # Import that checkout in an isolated process even when this tool is newer.
    command = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from core.inference.checkpoints import verify_inference_parents
job, model, frame, image = map(Path, sys.argv[2:])
result = verify_inference_parents(model, frame, image, job, all_checkpoint_files=True)
print(json.dumps(result))
"""
    paths = [Path(p).resolve() for p in (source_repo, job, model, frame, image)]
    result = subprocess.run([sys.executable, '-I', '-c', command, *map(str, paths)],
                            check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout)


def export_bundle(jobfile, model, frame, image, output, *, source_repo=REPO):
    jobfile, model, frame, image = [Path(p).resolve() for p in (jobfile, model, frame, image)]
    job_hash = sha(jobfile)
    source = verified_source(jobfile, model, frame, image, source_repo)
    committed = frame.parent.parent / 'COMMITTED.json'
    job = json.loads(jobfile.read_text())
    proof = json.loads(committed.read_text())
    if (source['stage'] != 'frame_GRPO' or source['optimizer_RNG_shards_rehashed'] is not True
            or job_hash != sha(jobfile) or job_hash != jobfile.with_suffix('.sha256').read_text().strip()
            or sha(committed) != source['committed_sha256']):
        raise ValueError('Missing or changed source training proof')
    with staged_directory(output) as stage:
        backbone = base_files(model)
        if backbone['config.json'] != job['base_model_config_sha256']:
            raise ValueError('Base model config changed since training')
        training = dict(stage='frame_GRPO', method=job['paper_method'], step=source['step'],
                        world_size=job['world_size'], all_checkpoint_files_verified=True,
                        job_sha256=job_hash, committed_sha256=source['committed_sha256'],
                        initial_frame_adapter_sha256=job['initial_adapter_sha256'],
                        frame_adapter_sha256=source['frame_adapter_sha256'],
                        image_adapter_sha256=source['image_adapter_sha256'],
                        base_model_config_sha256=job['base_model_config_sha256'],
                        protocol_sha256=job['protocol_sha256'], train_sha256=job['train_sha256'])
        config_hashes = {'frame': proof['file_sha256']['actor/lora_adapter/' + CONFIG],
                         'image': job['image_adapter_config_sha256']}
        exported = {}
        for role, original in [('frame', frame), ('image', image)]:
            path = stage / role
            path.mkdir()
            shutil.copyfile(original / WEIGHTS, path / WEIGHTS)
            (path / CONFIG).write_bytes(portable_config(original / CONFIG, config_hashes[role]))
            for name in [WEIGHTS, CONFIG]:
                exported[f'{role}/{name}'] = sha(path / name)
            if exported[f'{role}/{WEIGHTS}'] != training[f'{role}_adapter_sha256']:
                raise ValueError('Source adapter weights changed since verification')
        receipt = dict(schema_version=1, training=training, base_model=BASE_ID,
                       base_files_sha256=backbone, adapter_files_sha256=exported,
                       source_adapter_configs_sha256=config_hashes)
        (stage / 'manifest.json').write_bytes(json_bytes(receipt))
        digest = sha(stage / 'manifest.json')
        (stage / 'manifest.sha256').write_text(digest + '\n')
    return dict(bundle_sha256=digest, step=source['step'], stage=source['stage'])


def verify_bundle(bundle, model, expected_sha256=None):
    bundle = Path(bundle).resolve()
    expected = ADAPTER_FILES | {'manifest.json', 'manifest.sha256'}
    paths = list(bundle.rglob('*'))
    if (any(p.is_symlink() for p in paths)
            or {p.relative_to(bundle).as_posix() for p in paths if not p.is_dir()} != expected):
        raise ValueError('Unexpected or missing inference bundle files')
    digest = sha(bundle / 'manifest.json')
    if (digest != (bundle / 'manifest.sha256').read_text().strip()
            or (expected_sha256 is not None and digest != expected_sha256)):
        raise ValueError('Inference bundle manifest digest differs')
    receipt = json.loads((bundle / 'manifest.json').read_bytes())
    training = receipt['training']
    hashes = receipt['adapter_files_sha256']
    if (receipt['schema_version'] != 1 or receipt['base_model'] != BASE_ID
            or training['stage'] != 'frame_GRPO' or training['all_checkpoint_files_verified'] is not True
            or training['method'] not in {'GRPO', 'ReFiD-GRPO'} or training['world_size'] not in (4, 8)
            or type(training['step']) is not int or training['step'] <= 0
            or not re.fullmatch('[a-f0-9]{64}', training['committed_sha256'])
            or set(hashes) != ADAPTER_FILES
            or hashes['frame/' + WEIGHTS] != training['frame_adapter_sha256']
            or hashes['image/' + WEIGHTS] != training['image_adapter_sha256']
            or receipt['base_files_sha256']['config.json'] != training['base_model_config_sha256']):
        raise ValueError('Inconsistent portable GRPO training receipt')
    for name, expected_hash in hashes.items():
        if sha(bundle / name) != expected_hash:
            raise ValueError('Inference adapter file changed: ' + name)
    if base_files(model) != receipt['base_files_sha256']:
        raise ValueError('Local backbone files differ from the exported model identity')
    return dict(stage='frame_GRPO', step=training['step'], bundle_sha256=digest,
                committed_sha256=training['committed_sha256'],
                frame_adapter_sha256=training['frame_adapter_sha256'],
                image_adapter_sha256=training['image_adapter_sha256'])
