"""Exercise transfer and validation using synthetic CPU weights and rank shards."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.grpo.native.common import read, sha
from core.grpo.preparation import prepare
from core.inference.bundle import BASE_ID, CONFIG, WEIGHTS, REPO, verify_bundle


class PortableInference(unittest.TestCase):
    def setUp(self):
        from tests.test_fresh_grpo import FreshGRPO
        self.source = FreshGRPO(methodName='runTest')
        self.source.setUp()
        self.addCleanup(self.source.tearDown)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.receiver = Path(self.temp.name)
        self.bundle = self.receiver / 'export'
        self.model = self.source.model
        self.image = self.source.image
        self.source.write(self.image / CONFIG, {**read(self.image / CONFIG),
                                                'base_model_name_or_path': str(self.model)})
        (self.model / 'model-1.safetensors').write_bytes(b'synthetic backbone')
        self.source.write(self.model / 'model.safetensors.index.json', {'weight_map': {'w': 'model-1.safetensors'}})
        self.jobfile = prepare(self.source.args(max_steps=1))
        job = read(self.jobfile)
        checkpoint = Path(job['output_dir']) / 'global_step_1'
        self.actor = checkpoint / 'actor/lora_adapter'
        self.actor.mkdir(parents=True)
        (self.actor / WEIGHTS).write_bytes(b'synthetic trained frame adapter')
        shutil.copy(self.image / CONFIG, self.actor / CONFIG)
        files = ['TRAINING_STATE.json', 'dataloader.pt']
        files.extend(f'actor/{stem}_world_size_4_rank_{n}.pt'
                     for n in range(4) for stem in ('model', 'optim', 'extra_state'))
        for name in files:
            (checkpoint / name).write_bytes(name.encode())
        files += ['actor/lora_adapter/' + name for name in [WEIGHTS, CONFIG]]
        self.optim = checkpoint / 'actor/optim_world_size_4_rank_3.pt'
        proof = {key: job[key] for key in ('world_size', 'initial_adapter_sha256', 'base_model_config_sha256',
                 'selection_receipt_sha256', 'source_pool_sha256', 'train_sha256', 'protocol_sha256',
                 'group_size', 'prompt_batch', 'response_batch', 'code_lock')}
        self.source.write(checkpoint / 'COMMITTED.json', {
            **proof, 'status': 'PASS', 'stage': 'frame_GRPO', 'step': 1,
            'image_parent_sha256': job['frozen_image_adapter_sha256'], 'adapter_sha256': sha(self.actor / WEIGHTS),
            'native_save_reload_passed_all_ranks': True, 'file_sha256': {f: sha(checkpoint / f) for f in files}})

    def command(self, *args):
        return subprocess.run([sys.executable, str(REPO / 'tools/export_grpo_inference.py'), *map(str, args)],
                              capture_output=True, text=True)

    def export(self):
        return self.command('export', '--grpo-job', self.jobfile, '--model', self.model,
                            '--frame-adapter', self.actor, '--image-adapter', self.image, '--output', self.bundle,
                            '--source-repo', REPO)

    def test_relocate_without_training_tree_then_dispatch_workers(self):
        from core.data_preparation.benchmark import build_benchmark_inputs, materialize
        from tools.infer_dual_adapter import main
        result = self.export()
        self.assertEqual(result.returncode, 0, result.stderr)
        digest = json.loads(result.stdout)['bundle_sha256']
        self.assertNotIn(str(self.source.root), (self.bundle / 'manifest.json').read_text())
        for role in ('frame', 'image'):
            self.assertEqual(read(self.bundle / role / CONFIG)['base_model_name_or_path'], BASE_ID)
        local_model = self.receiver / 'relocated-model'
        shutil.copytree(self.model, local_model)
        bundle = self.receiver / 'renamed-bundle'
        self.bundle.rename(bundle)
        shutil.rmtree(self.source.root)
        result = self.command('verify', '--bundle', bundle, '--model', local_model, '--expected-sha256', digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        build = self.receiver / 'new-build'
        raw = self.source.raw_fixture
        build_benchmark_inputs(raw.raw, raw.tasks, build, splits=['test'])
        (self.receiver / 'videos').mkdir()
        (self.receiver / 'videos/3.mp4').write_bytes(b'synthetic video')

        class Pixels:
            def ensure_frames(self, request):
                for frame in request['frames']:
                    p = Path(frame['path'])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b'fixture pixel')
            def close(self):
                pass

        materialize(build, videos_root=self.receiver, extractor_factory=Pixels)
        args = SimpleNamespace(inputs=build/'inference/test_positive.json', limit=1, check_only=False,
                               output=self.receiver/'predictions.json', benchmark_build=build, bundle=bundle,
                               model=local_model, config=REPO/'configs/inference.json', gpus='0', workers_per_gpu=1)
        torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1))
        with patch.dict(sys.modules, {'torch': torch}), patch('core.inference.parallel.run_workers', return_value={}) as run:
            main(args)
        self.assertEqual((args.frame_adapter, args.image_adapter), (bundle/'frame', bundle/'image'))
        self.assertEqual(run.call_args.kwargs['run_context']['bundle_sha256'], digest)
        with self.assertRaisesRegex(ValueError, 'manifest digest'):
            verify_bundle(bundle, local_model, '0' * 64)
        weight = local_model / 'model-1.safetensors'
        weight.write_bytes(b'changed backbone with identical config')
        with self.assertRaisesRegex(ValueError, 'backbone files differ'):
            verify_bundle(bundle, local_model)
        weight.unlink()
        with self.assertRaisesRegex(ValueError, 'Missing or unexpected safetensors'):
            verify_bundle(bundle, local_model)
        (bundle / 'image' / CONFIG).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'adapter file changed'):
            verify_bundle(bundle, local_model)

    def test_source_shard_mismatch_aborts_export(self):
        self.optim.write_bytes(b'damaged')
        result = self.export()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Committed checkpoint file changed', result.stderr)
        self.assertFalse(self.bundle.exists())
