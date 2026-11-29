"""CPU validation and binding for newly constructed, explicitly supplied SFT labels."""
import hashlib
import json
import math
import re
from core.preparation import staged_directory
from pathlib import Path
from core.inference.frame_contract import strict_json

REPO = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def validate_records(rows, stage, source):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty newly generated ShareGPT dataset')
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) not in ({'messages', 'images'}, {'id', 'messages', 'images'}):
            raise ValueError('Expected messages/images records')
        messages, images = row['messages'], row['images']
        if (not isinstance(messages, list) or len(messages) != 3 or any(not isinstance(m, dict) for m in messages)
                or [m.get('role') for m in messages] != ['system', 'user', 'assistant']
                or any(set(m) != {'role', 'content'} or not isinstance(m['content'], str) or not m['content'].strip() for m in messages)):
            raise ValueError('Exactly system, user and assistant text messages required')
        if (not isinstance(images, list) or not images or any(not isinstance(p, str) for p in images)
                or (stage == 'image' and len(images) != 1)
                or (stage == 'frame' and not 1 <= len(images) <= 32)):
            raise ValueError('Image SFT uses one image; Frame SFT uses its supplied causal window')
        if (messages[1]['content'].count('<image>') != len(images)
                or any('<image>' in messages[i]['content'] for i in [0, 2])):
            raise ValueError('Image placeholder count differs')
        bound = []
        for image in images:
            path = Path(image)
            path = (source.parent / path).resolve() if not path.is_absolute() else path.resolve()
            if not path.is_file():
                raise FileNotFoundError('Materialize this run frames before SFT preparation: ' + str(path))
            from PIL import Image
            with Image.open(path) as checked:
                if min(checked.size) < 1:
                    raise ValueError('Empty training image: ' + str(path))
                checked.verify()
            bound.append(str(path))
        if stage == 'frame':
            answer = strict_json(messages[-1]['content'])
            if (not isinstance(answer, dict) or set(answer) != {'frame_id'}
                    or not isinstance(answer['frame_id'], str) or not re.fullmatch(r'F[0-9]{3}', answer['frame_id'])
                    or int(answer['frame_id'][1:]) >= len(images)):
                raise ValueError('Frame SFT supervises only a valid supplied FID')
        result.append(dict(messages=messages, images=bound))
    return result


def paper_settings(args):
    """Use the release recipe; hardware changes preserve its effective batch by default."""
    registry_path = REPO / 'configs/sft/recipes.json'
    recipe = getattr(args, 'recipe', None) or 'base'
    recipes = read(registry_path)['recipes']
    if recipe not in recipes or args.stage not in recipes[recipe]:
        raise ValueError('Unknown paper SFT recipe/stage')
    ref = recipes[recipe][args.stage]
    preset = REPO / ref['config']
    cfg = read(preset)
    if sha(preset) != ref['source_config_sha256']:
        raise ValueError('Paper SFT preset changed without updating its registry')
    world = getattr(args, 'world_size', None)
    world = 8 if world is None else world
    if type(world) is not int or world < 1:
        raise ValueError('Positive world_size required')
    micro, accumulation = getattr(args, 'micro_batch', None), getattr(args, 'accumulation', None)
    target = ref['effective_batch']
    if accumulation is not None and (type(accumulation) is not int or accumulation < 1):
        raise ValueError('Positive accumulation required')
    if micro is None:
        if world == 8 and accumulation is None:
            micro = 1
        else:
            candidates = [m for m in range(1, 5)
                          if (target == world * m * accumulation if accumulation is not None
                              else target % (world * m) == 0)]
            if not candidates:
                raise ValueError('Hardware cannot preserve the paper batch; supply micro-batch and accumulation explicitly')
            micro = max(candidates)
    if type(micro) is not int or micro < 1:
        raise ValueError('Positive micro_batch required')
    if accumulation is None:
        if target % (world * micro):
            raise ValueError('Supply accumulation explicitly to change the paper effective batch')
        accumulation = target // (world * micro)
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError('Positive accumulation required')
    seed = getattr(args, 'seed', None)
    seed = cfg['seed'] if seed is None else seed
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('Seed must be a nonnegative 31-bit integer')
    cfg.update(per_device_train_batch_size=micro, gradient_accumulation_steps=accumulation,
               seed=seed, data_seed=seed)
    return cfg, dict(recipe=recipe, world_size=world, micro_batch=micro, accumulation=accumulation,
        effective_batch=world * micro * accumulation, reference_effective_batch=target,
        paper_batch_matches=world * micro * accumulation == target,
        config_path=str(preset), preset_sha256=sha(preset), registry_path=str(registry_path))


def prepare(args):
    output, source, model = args.output.resolve(), args.dataset.resolve(), args.model.resolve()
    if output.exists():
        raise FileExistsError('Use a new output folder: ' + str(output))
    if args.stage not in {'image', 'frame'}:
        raise ValueError('Unknown SFT stage')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.run_name):
        raise ValueError('run-name must be a plain experiment identifier')
    cfg, settings = paper_settings(args)
    config_file = model / 'config.json'
    if read(config_file).get('model_type') != 'qwen3_vl':
        raise ValueError('The SFT backbone is Qwen3-VL, separate from the Qwen27B naming model')
    before = sha(source)
    rows = validate_records(read(source), args.stage, source)
    if sha(source) != before:
        raise ValueError('Dataset changed during preparation')
    cfg.update(model_name_or_path=str(model), dataset_dir=str(output / 'data'), dataset='train',
               output_dir=str(output / 'outputs'))
    image_origin = getattr(args, 'image_data_origin', None)
    if image_origin not in (None, 'cached', 'reader_generated'):
        raise ValueError('Unknown Image SFT data origin')
    parent_sha = parent_receipt_sha = None
    if args.stage == 'frame':
        if not args.image_parent:
            raise ValueError('Frame SFT2 requires its own completed Image SFT1 checkpoint')
        parent = args.image_parent.resolve()
        proof = read(parent / 'SAYCAN_STAGE.json')
        parent_sha, parent_receipt_sha = sha(parent / 'adapter_model.safetensors'), sha(parent / 'SAYCAN_STAGE.json')
        if (proof['stage'] != 'image_sft1' or proof['version'] != args.run_name
                or proof.get('paper_recipe') != settings['recipe']
                or proof['adapter_sha256'] != parent_sha
                or proof.get('native_assistant_CE') is not True
                or proof.get('completed') is not True
                or type(proof.get('step')) is not int or type(proof.get('expected_updates')) is not int
                or proof['expected_updates'] < 1 or proof['step'] != proof['expected_updates']
                or proof.get('base_model_config_sha256') != sha(config_file)):
            raise ValueError('Wrong or changed Image SFT1 parent/backbone/experiment')
        if image_origin is not None:
            raise ValueError('Frame SFT inherits its Image SFT parent data origin')
        image_origin = proof.get('image_data_origin') or 'reader_generated'
        cfg['adapter_name_or_path'] = str(parent)
    else:
        if args.image_parent:
            raise ValueError('Image SFT1 starts at the backbone, without an image parent')
        cfg.pop('adapter_name_or_path', None)
    info = dict(file_name='train.json', formatting='sharegpt',
                columns={'messages': 'messages', 'images': 'images'},
                tags={'role_tag': 'role', 'content_tag': 'content', 'user_tag': 'user', 'assistant_tag': 'assistant', 'system_tag': 'system'})
    media = {p: sha(p) for row in rows for p in row['images']}
    with staged_directory(output) as stage:
        write(stage / 'data/train.json', rows)
        write(stage / 'data/dataset_info.json', {'train': info})
        write(stage / 'config.json', cfg)
        updates = math.ceil(math.ceil(len(rows) / settings['world_size'] / settings['micro_batch']) / settings['accumulation'])
        job = dict(stage='image_sft1' if args.stage == 'image' else 'frame_sft2', version=args.run_name,
                   records=len(rows), world_size=settings['world_size'], paper_recipe=settings['recipe'],
                   global_batch=settings['effective_batch'], paper_settings=settings,
                   dataset_sha256=sha(stage / 'data/train.json'), config_sha256=sha(stage / 'config.json'),
                   source_file=str(source), source_sha256=before, image_data_origin=image_origin or 'reader_generated',
                   image_parent_sha256=parent_sha, image_parent_receipt_sha256=parent_receipt_sha,
                   base_model_config=str(config_file), base_model_config_sha256=sha(config_file),
                   dataset_info_sha256=sha(stage / 'data/dataset_info.json'),
                   runtime_sha256={str(p): sha(p) for p in [Path(__file__).resolve(),
                       REPO / 'core/preparation.py', REPO / 'core/training/train_release.py', REPO / 'tools/train_sft.py',
                       Path(settings['config_path']), Path(settings['registry_path'])]},
                   media_sha256=media, updates_per_epoch=updates,
                   expected_updates=math.ceil(float(cfg['num_train_epochs']) * updates), GPU_work=False)
        audit_path = source.with_suffix('.audit.json')
        if audit_path.is_file():
            job['source_audit'] = dict(path=str(audit_path), sha256=sha(audit_path))
        write(stage / 'job.json', job)
        (stage / 'job.sha256').write_text(sha(stage / 'job.json') + '\n')
    return output / 'job.json'


def verify_job(jobfile):
    jobfile = Path(jobfile).resolve()
    if sha(jobfile) != jobfile.with_suffix('.sha256').read_text().strip():
        raise ValueError('SFT job metadata changed')
    job, directory = read(jobfile), jobfile.parent
    if (sha(directory / 'config.json') != job['config_sha256']
            or sha(directory / 'data/train.json') != job['dataset_sha256']
            or sha(job['source_file']) != job['source_sha256']
            or sha(job['base_model_config']) != job['base_model_config_sha256']
            or sha(directory / 'data/dataset_info.json') != job['dataset_info_sha256']):
        raise ValueError('Prepared SFT data/config/backbone changed')
    for path, digest in job['runtime_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Prepared SFT runtime changed: ' + path)
    for path, digest in job['media_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Prepared SFT image changed: ' + path)
    if 'source_audit' in job and sha(job['source_audit']['path']) != job['source_audit']['sha256']:
        raise ValueError('Generated dataset audit changed')
    cfg = read(directory / 'config.json')
    if job['stage'] == 'frame_sft2':
        parent = Path(cfg['adapter_name_or_path'])
        if (sha(parent / 'adapter_model.safetensors') != job['image_parent_sha256']
                or sha(parent / 'SAYCAN_STAGE.json') != job['image_parent_receipt_sha256']):
            raise ValueError('Prepared Image SFT1 parent changed')
    return job
