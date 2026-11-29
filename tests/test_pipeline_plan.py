"""Outer-journal resumes recheck real fixture pixels before skipping stages."""
import copy
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from core.data_preparation import benchmark
from tests import test_fresh_pipeline as augmentation_fixture
from tests import test_raw_benchmark_inputs as raw_fixture
from tools import run_pipeline as outer


REPO = Path(__file__).resolve().parents[1]


class PipelineResumePixels(unittest.TestCase):
    def test_paper_plan_only_changes_data_not_sft_or_grpo_recipes(self):
        config = self.config()
        config['verifiers'] = ['human','gemini','claude','kimi']
        plan = outer.run(config, '/work/test-plan-only')['commands']
        common = next(x for x in plan if x['name']=='augmentation_prepare')['command']
        self.assertIn('--benchmark-build',common)
        for arm in config['verifiers']:
            for stage in ['image','frame']:
                command = next(x for x in plan if x['name']==arm+'_'+stage+'_prepare')['command']
                self.assertEqual(command[command.index('--recipe')+1],arm)
                self.assertEqual(command[command.index('--seed')+1],'20261004')
                self.assertEqual(command[command.index('--micro-batch')+1],'1')
                self.assertEqual(command[command.index('--world-size')+1],'8')
            command = next(x for x in plan if x['name']==arm+'_grpo_prepare')['command']
            self.assertEqual(command[command.index('--method')+1],'ReFiD-GRPO')
            self.assertEqual(command[command.index('--seed')+1],'20261006')

    def test_human_pause_resumes_same_run_without_repeating_completed_stage(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'run'
            config = self.config()
            config['verifiers'] = ['human']
            plan = [dict(name='augmentation_frames', command=['frames'], markers=[], arm=None),
                    dict(name='augmentation_generate', command=['generate'], markers=[], arm=None)]
            with patch.object(outer, 'steps', return_value=plan):
                runner = Mock(side_effect=[subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 3)])
                result = outer.run(config, output, execute=True, runner=runner)
                self.assertEqual(result['status'], 'AWAITING_HUMAN_REVIEW')
                saved = benchmark.read(output/'pipeline.json')
                self.assertIn('augmentation_frames', saved['completed'])
                self.assertNotIn('augmentation_generate', saved['completed'])
                self.assertNotIn('last_failure', saved)
                runner = Mock(return_value=subprocess.CompletedProcess([], 0))
                result = outer.run(config, output, execute=True, runner=runner)
                self.assertEqual(result['status'], 'COMPLETE')
                runner.assert_called_once_with(['generate'], cwd=REPO)

    def config(self):
        config = outer.load_config(REPO / 'configs/pipeline.json')
        # The runner below is always an explicit no-op; no command is executed.
        for name in ['cpu_python', 'sft_python', 'grpo_python', 'inference_python']:
            config[name] = sys.executable
        return config

    def completed_journal(self, output, marker, stage):
        """Record a COMPLETE outer stage while preserving its real input context."""
        entry = dict(name=stage, command=['synthetic-no-op'], markers=[str(marker)], arm=None)
        runner = Mock(return_value=subprocess.CompletedProcess(['synthetic-no-op'], 0))
        config = self.config()
        planner = patch.object(outer, 'steps', return_value=[entry])
        planner.start()
        self.addCleanup(planner.stop)
        result = outer.run(config, output, execute=True, runner=runner)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(runner.call_count, 1)
        journal = benchmark.read(output / 'pipeline.json')
        self.assertEqual(journal['status'], 'COMPLETE')
        self.assertIn(stage, journal['completed'])
        runner.reset_mock()
        # Healthy resumes must still succeed without rerunning the stage.
        resumed = outer.run(config, output, execute=True, runner=runner)
        self.assertEqual(resumed['status'], 'COMPLETE')
        runner.assert_not_called()
        self.assertEqual(benchmark.read(output / 'pipeline.json'), journal)
        return config, runner, copy.deepcopy(journal)

    def test_complete_raw_journal_rejects_changed_decoded_pixel_before_skipping(self):
        fixture = raw_fixture.RawBenchmarkInputs()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        decoded, _ = fixture.build('pipeline/benchmark', splits=['train'])
        output = decoded.parent
        videos = fixture.root / 'videos'
        (videos / 'videos').mkdir(parents=True)
        (videos / 'videos/1.mp4').write_bytes(b'CPU fixture: no video decoding')

        class CPUExtractor:
            def ensure_frames(self, request):
                for frame in request['frames']:
                    path = Path(frame['path'])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new('RGB', (12, 10), (frame['original_frame_idx'], 30, 40)).save(path)

            def close(self):
                pass

        receipt = benchmark.materialize(decoded, videos_root=videos, extractor_factory=CPUExtractor)
        self.assertEqual(receipt['status'], 'COMPLETE')
        config, runner, journal = self.completed_journal(output, decoded / 'manifest.json', 'raw_frames')
        marker_sha = outer.sha(decoded / 'manifest.json')
        receipt_sha = outer.sha(decoded / 'materialized.json')
        changed = Path(next(iter(receipt['frames'])))
        Image.new('RGB', (12, 10), (210, 20, 30)).save(changed)
        self.assertEqual(outer.sha(decoded / 'manifest.json'), marker_sha)
        self.assertEqual(outer.sha(decoded / 'materialized.json'), receipt_sha)

        with self.assertRaisesRegex(ValueError, 'Decoded frame changed'):
            outer.run(config, output, execute=True, runner=runner)
        runner.assert_not_called()
        self.assertEqual(benchmark.read(output / 'pipeline.json'), journal)

    def test_complete_augmentation_journal_rejects_changed_accepted_image_before_skipping(self):
        fixture = augmentation_fixture.FreshPipeline()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        fixture.output = fixture.output.parent / 'pipeline' / 'augmentation'
        fixture.output.mkdir(parents=True)
        fixture.config['active_verifiers'] = ['gemini']
        fixture.fixture()
        result, reviewer, backend = fixture.run_fake()
        self.assertEqual(result['accepted'], {'gemini': 1})
        # This uses the real naming, stage seals and load_prefix/load_media
        # validation. Only model responses and render generation are CPU fakes.
        output = fixture.output.parent
        config, runner, journal = self.completed_journal(
            output, fixture.output / 'COMPLETE.json', 'augmentation_generate')
        done_sha = outer.sha(fixture.output / 'COMPLETE.json')
        accepted_path = fixture.output / 'accepted/gemini.json'
        accepted_sha = outer.sha(accepted_path)
        accepted = benchmark.read(accepted_path)[0]
        image_path = Path(accepted['final_image_path'])
        original_image = image_path.read_bytes()
        calls_before = (len(reviewer.calls), len(backend.events))
        Image.new('RGB', (64, 48), (90, 80, 70)).save(image_path)
        self.assertEqual(outer.sha(fixture.output / 'COMPLETE.json'), done_sha)
        self.assertEqual(outer.sha(accepted_path), accepted_sha)

        with self.assertRaisesRegex(ValueError, 'Accepted image changed'):
            outer.run(config, output, execute=True, runner=runner)
        runner.assert_not_called()
        self.assertEqual((len(reviewer.calls), len(backend.events)), calls_before)
        self.assertEqual(benchmark.read(output / 'pipeline.json'), journal)

        # Removing an intermediate receipt must not make COMPLETE bypass
        # downstream validation. Restore the valid image first to isolate it.
        image_path.write_bytes(original_image)
        healthy = outer.run(config, output, execute=True, runner=runner)
        self.assertEqual(healthy['status'], 'COMPLETE')
        runner.assert_not_called()
        (fixture.output / 'common_prefix.json').unlink()
        with self.assertRaises(FileNotFoundError):
            outer.run(config, output, execute=True, runner=runner)
        runner.assert_not_called()
        self.assertEqual(benchmark.read(output / 'pipeline.json'), journal)


if __name__ == '__main__':
    unittest.main()
