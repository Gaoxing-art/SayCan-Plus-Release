"""Reader CLI and cache integrity checks; the executed stages below are CPU-only."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from core.training import preparation as sft
from tests import test_fresh_sft, test_raw_benchmark_inputs
from tools import run_pipeline as pipeline


class CachedPipeline(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.raw = test_raw_benchmark_inputs.RawBenchmarkInputs()
        self.raw.setUp()
        self.addCleanup(self.raw.tearDown)
        (self.raw.raw/'tasks.json').write_bytes(self.raw.tasks.read_bytes())
        self.pixel = self.folder/'image.png'
        Image.new('RGB', (8, 8), 'red').save(self.pixel)
        self.labels = self.folder/'labels.json'
        self.labels.write_text(json.dumps([dict(images=['image.png'], messages=[
            dict(role='system', content='Read the image.'),
            dict(role='user', content='<image> Name the item.'),
            dict(role='assistant', content='cup')])]))
        self.model = self.folder/'model'
        self.model.mkdir()
        (self.model/'config.json').write_text('{"model_type":"qwen3_vl"}')
        config = pipeline.load_config(pipeline.REPO/'configs/pipeline.json')
        config.update({key: sys.executable for key in
                       ('cpu_python', 'sft_python', 'inference_python', 'grpo_python')})
        config.update(dataset=str(self.raw.raw), model=str(self.model),
                      augmentation_config=str(self.folder/'unused.json'))
        self.cfg = self.folder/'config.json'
        self.cfg.write_text(json.dumps(config))
        self.output = self.folder/'run'

    def test_cli_plans_the_filtered_chain_with_no_api_or_fresh_augmentation(self):
        cli = [sys.executable, str(pipeline.REPO/'tools/run_pipeline.py'), '--config', str(self.cfg),
               '--output', str(self.output), '--cached-image-labels', str(self.labels), '--task-ids', '1', '3',
               '--verifier', 'human', '--grpo_steps', '1', '--profile-max-new-tokens', '256',
               '--profile-thinking-token-budget', '128']
        plan = json.loads(subprocess.run(cli, text=True, check=True, capture_output=True).stdout)
        commands = {step['name']: step['command'] for step in plan['commands']}
        self.assertEqual(plan['image_data_origin'], 'cached')
        self.assertEqual((plan['label_records'], plan['distinct_images'], plan['paid_API_calls']), (1, 1, 0))
        self.assertFalse(self.output.exists())
        self.assertFalse(any(k.startswith('augmentation_') or k.endswith('_labels') for k in commands))
        self.assertEqual(commands['raw_build'][-3:], ['--task-ids', '1', '3'])
        self.assertIn('--image-data-origin', commands['human_image_prepare'])
        self.assertIn(str(self.labels), commands['human_image_prepare'])
        self.assertIn('human', commands['human_frame_prepare'])
        self.assertEqual(commands['human_profile_prepare'][-4:],
                         ['--max-new-tokens', '256', '--thinking-token-budget', '128'])
        self.assertEqual(commands['human_grpo_prepare'][commands['human_grpo_prepare'].index('--max-steps')+1], '1')
        self.assertTrue(any('global_step_1/' in arg for arg in commands['human_inference']))
        self.assertIn('human_evaluation', commands)

    def test_real_cpu_preparations_and_resume_bind_cache_contents(self):
        self.labels.with_suffix('.audit.json').write_text('{"receipt":"test"}')
        cfg = pipeline.load_config(self.cfg, cached_image_labels=self.labels, task_ids=[1, 3],
                                   verifiers=['human'], grpo_steps=1)
        cpu_steps = [s for s in pipeline.steps(cfg, self.output) if s['name'] in
                     ('raw_build', 'human_image_prepare')]
        with patch.object(pipeline, 'steps', return_value=cpu_steps):
            result = pipeline.run(cfg, self.output, execute=True)
            self.assertEqual(result['status'], 'COMPLETE')
            ids = json.loads((self.output/'benchmark/manifest.json').read_text())
            self.assertEqual(ids['tasks_path'], str(self.raw.raw/'tasks.json'))
            self.assertEqual(ids['counts']['val']['tasks'], 0)
            self.assertEqual(ids['counts']['test']['tasks'], 1)
            job = sft.verify_job(self.output/'human/image_sft/job.json')
            self.assertEqual(job['image_data_origin'], 'cached')
            self.assertEqual(job['media_sha256'], {str(self.pixel): pipeline.sha(self.pixel)})
            runner = Mock()
            pipeline.run(cfg, self.output, execute=True, runner=runner)
            for path in (self.labels, self.labels.with_suffix('.audit.json'), self.pixel):
                original = path.read_bytes()
                try:
                    if path == self.pixel:
                        Image.new('RGB', (8, 8), 'blue').save(path)
                    else:
                        path.write_bytes(original + b' ')
                    with self.assertRaisesRegex(ValueError, 'Cached image'):
                        pipeline.run(cfg, self.output, execute=True, runner=runner)
                finally:
                    path.write_bytes(original)
            runner.assert_not_called()

    def test_frame_sft_inherits_the_origin_in_its_parent(self):
        fixture = test_fresh_sft.FreshSFT()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for metadata, expected in [({}, 'reader_generated'), ({'image_data_origin':'cached'}, 'cached')]:
            args = fixture.args(stage='frame', parent=fixture.parent(**metadata))
            self.assertEqual(sft.verify_job(sft.prepare(args))['image_data_origin'], expected)

    def test_invalid_selection_and_cached_images_fail_early(self):
        for extra in (dict(verifiers=['kimi', 'human']), dict(task_ids=[1,1]),
                      dict(task_ids=[0]), dict(profile_max_new_tokens=2, profile_thinking_token_budget=2)):
            with self.assertRaises(ValueError):
                pipeline.load_config(self.cfg, cached_image_labels=self.labels, **extra)
        fresh = pipeline.load_config(self.cfg, task_ids=[1, 3])
        commands = {step['name']: step['command'] for step in pipeline.steps(fresh, self.output)}
        self.assertEqual(commands['augmentation_prepare'][-3:], ['--task-ids', '1', '3'])
        self.assertIn('augmentation_generate', commands)
        cfg = pipeline.load_config(self.cfg, cached_image_labels=self.labels, task_ids=[1])
        self.pixel.unlink()
        with self.assertRaises(FileNotFoundError):
            pipeline.run(cfg, self.output)
