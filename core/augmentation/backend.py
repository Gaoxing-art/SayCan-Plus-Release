"""Local SAM/FLUX workers for fresh runs, with no execution on import/preparation.

Model file metadata and small configuration files are fingerprinted. Large weight
contents are deliberately not hashed, so these records are not weight identity
proofs. No historical mask, image, judgment, or run directory is consulted.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .protocol import validate_backend_fields
from .native import assets, render_assets
from .native.common import atomic, canonical, freeze, identity, read, sha
from .native.placement_policy import validate_position


class ExecutionRequired(RuntimeError):
    """A missing local model result requires explicit execute=True."""


def clean_worker_environment(environment):
    """Keep local runtime/model paths, remove all credential-like variables."""
    sensitive = re.compile(r'TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|API.?KEY|ACCESS.?KEY|KEY.?FILE|PRIVATE.?KEY|BEARER|SERVICE.?ACCOUNT', re.I)
    result = {}
    for name, value in environment.items():
        if sensitive.search(name) or name.startswith(('GR_', 'OPENAI_', 'ANTHROPIC_', 'KIMI_', 'GEMINI_')):
            continue
        if re.search(r'://[^/@\s]+:[^/@\s]+@|hf_[A-Za-z0-9]{24,}|sk-[A-Za-z0-9]{20,}|^Bearer ', value):
            continue
        result[name] = value
    result.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    return result


def model_source_fingerprint(path, declared_revision=None):
    """Fingerprint configs and weight metadata without reading weight payloads."""
    root = Path(path).expanduser().resolve()
    configurations = {}
    weight_metadata = []
    if root.exists():
        if not root.is_dir():
            raise ValueError('Model path must be a directory: ' + str(root))
        for file in sorted(root.rglob('*')):
            if not file.is_file():
                continue
            relative = str(file.relative_to(root))
            info = file.stat()
            if file.suffix.lower() in {'.safetensors', '.bin', '.pt', '.pth', '.ckpt'}:
                weight_metadata.append(dict(path=relative, bytes=info.st_size, mtime_ns=info.st_mtime_ns))
            elif file.suffix.lower() in {'.json', '.yaml', '.yml', '.txt', '.toml'} and info.st_size <= 2 * 1024 * 1024:
                configurations[relative] = sha(file)
    return dict(path=str(root), exists=root.is_dir(), declared_revision=declared_revision,
                configuration_sha256=configurations, weight_file_metadata=weight_metadata,
                weights_content_hashed=False,
                identity_scope='Configuration content + weight names/sizes/mtimes; not a weight-content identity proof')


class NativeBackend:
    def __init__(self, config, output, execute=False):
        if type(execute) is not bool:
            raise TypeError('execute must be a boolean')
        self.execute = execute
        self.output = Path(output).expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.repo = Path(__file__).resolve().parents[2]
        self.config = dict(config)
        validate_backend_fields(self.config)
        for key in ['sam2_model_path', 'flux_model_path']:
            if not self.config.get(key):
                raise ValueError('Missing backend configuration: ' + key)
            self.config[key] = str(Path(self.config[key]).expanduser().resolve())
        defaults = dict(sam2_python=sys.executable, flux_python=sys.executable, sam2_device='cuda',
                        sam2_cpu_threads=4, flux_steps=28, flux_guidance_scale=4.0, flux_ROI_size=512)
        self.config = {**defaults, **self.config}
        if self.config['sam2_device'] not in {'cuda', 'cpu'}:
            raise ValueError('SAM device must be cpu or cuda')
        if (self.config['flux_steps'], self.config['flux_guidance_scale'], self.config['flux_ROI_size']) != (28, 4.0, 512):
            raise ValueError('This native FLUX recipe requires steps=28, guidance=4, ROI=512')
        self.config['flux_guidance_scale'] = float(self.config['flux_guidance_scale'])
        if type(self.config['sam2_cpu_threads']) is not int or self.config['sam2_cpu_threads'] < 1:
            raise ValueError('SAM CPU thread count must be positive')
        if any(re.search(r'API.?KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL', key, re.I) for key in self.config):
            raise ValueError('Backend configs must not contain credentials')
        canonical(self.config)
        self.fingerprint = dict(protocol='saycan-fresh-native-v1', config_sha256=identity(self.config),
                                models=self._model_fingerprints(),
                                code_sha256={p.name: sha(p) for p in sorted((Path(__file__).parent / 'native').glob('*.py'))},
                                backend_sha256=sha(__file__))
        self.worker_config = {**self.config, '_backend_fingerprint': self.fingerprint}
        self.config_path = self.output / 'backend_config.json'
        freeze(self.config_path, self.worker_config)
        audit_path = self.output / 'backend_audit.json'
        if audit_path.exists():
            saved = read(audit_path)
            if (saved.get('backend_fingerprint') != self.fingerprint or not isinstance(saved.get('events'), list)
                    or saved.get('GPU_started') not in (False, True, None)):
                raise ValueError('Previous backend audit belongs to another source/config or is malformed')
            self.events = saved['events']
            self.gpu_started = saved['GPU_started']
            self.gpu_start_status = saved.get('GPU_start_status',
                'COMPLETED_GPU_WORKER' if self.gpu_started is True else 'REQUESTED_UNVERIFIED' if self.gpu_started is None else 'NOT_REQUESTED')
        else:
            self.events = []
            self.gpu_started = False
            self.gpu_start_status = 'NOT_REQUESTED'
        self._audit('SESSION_PREPARED', execute=self.execute, weights_content_hashed=False)

    def _model_fingerprints(self):
        return {name: model_source_fingerprint(self.config[name + '_model_path'], self.config.get(name + '_model_revision'))
                for name in ['sam2', 'flux']}

    def _check_models(self):
        if self._model_fingerprints() != self.fingerprint['models']:
            raise ValueError('Model source metadata/configuration changed since backend preparation')

    def preflight(self):
        """Check local files/executables before any paid call; load no models.

        Presence and nonempty metadata are checked, not tensor deserialization or
        complete dependency compatibility. Large weight contents remain unhashed.
        """
        self._check_models()
        models, executables = {}, {}
        for name in ['sam2', 'flux']:
            value = self.fingerprint['models'][name]
            if not value['exists']:
                raise FileNotFoundError('Required local model directory is missing: ' + value['path'])
            configurations = [Path(value['path']) / file for file in value['configuration_sha256']
                              if Path(file).suffix.lower() in {'.json', '.yaml', '.yml', '.toml'}
                              and (Path(value['path']) / file).stat().st_size > 0]
            if not configurations:
                raise ValueError('Required local model has no small configuration files: ' + name)
            for configuration in configurations:
                if configuration.suffix.lower() == '.json':
                    read(configuration)
            nonempty_weights = [x for x in value['weight_file_metadata'] if x['bytes'] > 0]
            if not nonempty_weights:
                raise ValueError('Required local model has no nonempty weight files: ' + name)
            models[name] = dict(path=value['path'], configuration_files=len(configurations),
                                nonempty_weight_files=len(nonempty_weights), weights_content_hashed=False)
            configured = str(self.config[name + '_python'])
            located = shutil.which(configured)
            if not located or not Path(located).is_file() or not os.access(located, os.X_OK):
                raise ValueError('Required worker Python is not executable: ' + configured)
            executable = Path(located).resolve()
            stat = executable.stat()
            executables[name] = dict(path=str(executable), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        result = dict(status='LOCAL_RESOURCES_PRESENT', models=models, python_executables=executables,
                      GPU_started=False, API_calls=0, weights_content_hashed=False,
                      tensor_loadability_and_environment_compatibility_verified=False)
        self._audit('LOCAL_PREFLIGHT_PASSED', result=result)
        return result

    def _audit(self, event, **details):
        self.events.append(dict(event=event, **details))
        atomic(self.output / 'backend_audit.json', dict(execute=self.execute, GPU_started=self.gpu_started,
                                                      GPU_start_status=self.gpu_start_status,
                                                      backend_fingerprint=self.fingerprint, events=self.events))

    def _inside(self, path):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(self.output):
            raise ValueError('Backend result must remain inside this run output: ' + str(path))
        return resolved

    @contextlib.contextmanager
    def _lock(self):
        with (self.output / '.model_worker.lock').open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _environment(self, gpu=None):
        environment = clean_worker_environment(os.environ)
        environment.update(SAYCAN_AUGMENT_CONFIG=str(self.config_path),
                           OMP_NUM_THREADS=str(self.config['sam2_cpu_threads']),
                           MKL_NUM_THREADS=str(self.config['sam2_cpu_threads']), PYTHONDONTWRITEBYTECODE='1')
        if gpu is not None:
            environment['CUDA_VISIBLE_DEVICES'] = gpu
        elif self.config['sam2_device'] == 'cpu':
            environment['CUDA_VISIBLE_DEVICES'] = ''
        return environment

    def _launch(self, executable, module, arguments, gpu=None):
        if not self.execute:
            self._audit('EXECUTION_BLOCKED', module=module)
            raise ExecutionRequired('Explicit execute=True is required for local SAM/FLUX model execution')
        self._check_models()
        uses_gpu = gpu is not None or self.config['sam2_device'] == 'cuda'
        if uses_gpu and self.gpu_started is not True:
            self.gpu_started = None
            self.gpu_start_status = 'REQUESTED_UNVERIFIED'
        self._audit('WORKER_REQUESTED', module=module, gpu=gpu, GPU_execution_requested=uses_gpu,
                    GPU_start_confirmed=None if uses_gpu else False)
        try:
            subprocess.run([str(executable), '-B', '-m', module, *map(str, arguments)],
                           check=True, cwd=self.repo, env=self._environment(gpu))
        except Exception as exc:
            self._audit('WORKER_FAILED', module=module, error_type=type(exc).__name__,
                        returncode=getattr(exc, 'returncode', None))
            raise
        if uses_gpu:
            self.gpu_started = True
            self.gpu_start_status = 'COMPLETED_GPU_WORKER'
        self._audit('WORKER_COMPLETED', module=module)

    def segment(self, rows):
        self._check_models()
        rows = list(rows)
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError('Duplicate segmentation row IDs')
        results, jobs = {}, []
        for row in rows:
            with assets.checked_image(row):
                pass
            contract = dict(row_id=row['id'], image_sha256=row['image_sha256'], bbox=assets.box_prompt(row),
                            width=row['width'], height=row['height'], backend_fingerprint=self.fingerprint)
            folder = self._inside(self.output / 'segmentation' / identity(contract))
            receipt = folder / 'segment_receipt.json'
            if receipt.exists():
                saved = read(receipt)
                if saved['contract'] != contract or saved['asset_sha256'] != sha(folder / 'asset.json'):
                    raise ValueError('Segmentation cache contract or metadata changed')
                value = read(folder / 'asset.json')
                for path in value.get('files_sha256', {}):
                    self._inside(path)
                results[row['id']] = assets.validate_asset(value, row)
            else:
                jobs.append(dict(donor=row, output=str(folder), contract=contract))
        if jobs:
            spec = self.output / 'segmentation' / ('batch-' + identity(jobs) + '.json')
            freeze(spec, dict(config=self.worker_config, jobs=jobs))
            with self._lock():
                self._launch(self.config['sam2_python'], 'core.augmentation.native.assets', ['--jobs', spec])
            for job in jobs:
                folder = Path(job['output'])
                value = assets.validate_asset(read(folder / 'asset.json'), job['donor'])
                if value.get('diagnostics', {}).get('backend_contract_sha256') != identity(job['contract']):
                    raise ValueError('SAM result has no matching new-run contract')
                for path in value.get('files_sha256', {}):
                    self._inside(path)
                freeze(folder / 'segment_receipt.json', dict(contract=job['contract'], asset_sha256=sha(folder / 'asset.json')))
                results[job['donor']['id']] = value
        self._audit('SEGMENTATION_VERIFIED', rows=len(results), new_rows=len(jobs))
        return results

    def _job(self, job):
        context = job.get('required_context', [])
        if (not isinstance(context, list) or any(not isinstance(x, str) or not x.strip() for x in context)
                or len(set(context)) != len(context)):
            raise ValueError('required_context must contain distinct nonempty strings')
        self._local_asset(job['donor_asset'], job['donor'])
        return {**job, 'required_context': list(job.get('required_context', [])), 'backend_fingerprint': self.fingerprint}

    def _local_asset(self, asset, row):
        assets.validate_asset(asset, row)
        for path in asset.get('files_sha256', {}):
            self._inside(path)

    def plan_request(self, job, ready_asset, previous, out):
        self._local_asset(ready_asset, job['ready'])
        out = self._inside(out)
        out.mkdir(parents=True, exist_ok=True)
        return render_assets.plan_request(self._job(job), ready_asset, previous, out)

    def prepare(self, job, ready_asset, plan, previous, out, attempt):
        if type(attempt) is not int or not 1 <= attempt <= 3:
            raise ValueError('Each donor has at most three numbered attempts')
        job = self._job(job)
        self._local_asset(ready_asset, job['ready'])
        out = self._inside(out)
        if (out / 'render_inputs.json').exists():
            info = read(out / 'render_inputs.json')
            expected = dict(job_sha256=identity(job), plan_sha256=identity(plan), previous_sha256=identity(previous),
                            protected_asset_sha256=identity(ready_asset), backend_fingerprint=self.fingerprint,
                            case_id=job['case_id'], attempt=attempt)
            if any(info.get(k) != value for k, value in expected.items()):
                raise ValueError('Prepared render inputs differ from this request')
            self._validate_info(info)
            geometry, protected, _, _ = render_assets.geometry(job, ready_asset)
            position = validate_position(plan, geometry, [x['bbox_pixel'] for x in previous if x.get('bbox_pixel')], protected)
            if read(out / 'position_check.json') != position or position['bbox_pixel'] != info['object_bbox_pixel']:
                raise ValueError('Cached placement check changed')
            return info, position
        return render_assets.prepare(job, ready_asset, plan, previous, out, attempt)

    def _validate_info(self, info):
        from PIL import Image
        out = self._inside(info['output_dir'])
        if read(out / 'render_inputs.json') != info or info.get('backend_fingerprint') != self.fingerprint:
            raise ValueError('Render inputs/config differ from their frozen contract')
        for path in info['files_sha256']:
            self._inside(path)
        render_assets.verify_inputs(info)
        if (type(info.get('attempt')) is not int or not 1 <= info['attempt'] <= 3
                or type(info.get('seed')) is not int
                or info['seed'] != int(identity([info['case_id'], info['attempt']])[:8], 16)):
            raise ValueError('Render seed/attempt must derive only from the shared case and attempt')
        with Image.open(info['original_image_path']) as original:
            width, height = original.size
        box = info['object_bbox_pixel']
        if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
                or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
            raise ValueError('Render bbox must use valid native integer pixels')
        normalized = [round(value / (width if index % 2 == 0 else height) * 1000, 4)
                      for index, value in enumerate(box)]
        if info['object_bbox_norm1000'] != normalized:
            raise ValueError('Normalized bbox differs from native canvas geometry')
        return out

    def _generation(self, info):
        import numpy as np
        from PIL import Image
        out = self._validate_info(info)
        value = read(out / 'generation.json')
        final = self._inside(value['final_image_path'])
        if (value.get('render_inputs_sha256') != sha(out / 'render_inputs.json') or
                value.get('backend_fingerprint') != self.fingerprint or value['final_image_sha256'] != sha(final)):
            raise ValueError('Generated image cache fingerprint changed')
        expected = dict(case_id=info['case_id'], attempt=info['attempt'], seed=info['seed'],
                        actual_bbox_pixel=info['object_bbox_pixel'], actual_bbox_norm1000=info['object_bbox_norm1000'],
                        model_path=self.config['flux_model_path'], steps=self.config['flux_steps'],
                        guidance=self.config['flux_guidance_scale'], scale=1.0, requires_visual_review=True,
                        FLUX_only_exterior_shadow_and_seams=True)
        if any(type(value.get(k)) is not type(wanted) or value[k] != wanted for k, wanted in expected.items()):
            raise ValueError('Generated image metadata differs from the frozen render request')
        with Image.open(final) as image:
            checks = render_assets.audit(info, np.asarray(image.convert('RGB')))
        if checks != value['checks'] or value['actual_bbox_pixel'] != info['object_bbox_pixel']:
            raise ValueError('Generated image cache failed independent pixel/geometry audit')
        if value.get('program_pass') is not checks['program_pass']:
            raise ValueError('Generation PASS disagrees with program evidence')
        if value.get('status') != ('PASS' if checks['program_pass'] else 'FAIL'):
            raise ValueError('Generation status disagrees with program evidence')
        return value

    def render_many(self, infos, gpu='0'):
        self._check_models()
        infos = list(infos)
        if not isinstance(gpu, str) or not gpu.isdigit():
            raise ValueError('gpu must be one nonnegative CUDA device index string')
        if len({value['case_id'] for value in infos}) != len(infos):
            raise ValueError('A batch must contain one attempt per case')
        results, pending = {}, []
        for info in infos:
            out = self._validate_info(info)
            if (out / 'generation.json').exists():
                results[info['case_id']] = self._generation(info)
            else:
                pending.append(info)
        if pending:
            batch = self.output / 'render_batches' / (identity(pending) + '.json')
            freeze(batch, pending)
            with self._lock():
                # A complete batch shares one encoder load and one editor load.
                for phase in ['encode', 'edit']:
                    self._launch(self.config['flux_python'], 'core.augmentation.native.flux_worker',
                                 [phase, '--jobs', batch], gpu)
            for info in pending:
                results[info['case_id']] = self._generation(info)
        self._audit('GENERATION_VERIFIED', cases=len(results), new_cases=len(pending))
        return results

    def review_request(self, job, info, generation):
        if generation != self._generation(info):
            raise ValueError('Visual review must use this run\'s audited generation')
        return render_assets.review_request(self._job(job), info, generation)
