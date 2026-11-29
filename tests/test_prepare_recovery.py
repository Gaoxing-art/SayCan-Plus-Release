"""Fault-injection checks: retry CPU preparation without losing completed work."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.preparation import staged_directory
from core.training import preparation as sft
from core.augmentation import protocol
from tools import run_pipeline as pipeline


class PreparationRecovery(unittest.TestCase):
    def test_sft_partial_write_is_preserved_and_retry_uses_final_paths(self):
        from tests.test_fresh_sft import FreshSFT
        fixture = FreshSFT(); fixture.setUp(); self.addCleanup(fixture.tearDown); self.addCleanup(fixture.doCleanups)
        args = fixture.args(); original = sft.write
        def fail(path, value):
            original(path, value)
            if Path(path).name == 'train.json':
                raise OSError('injected disk interruption')
        with patch.object(sft, 'write', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'injected'): sft.prepare(args)
        self.assertFalse(args.output.exists())
        backups = list(args.output.parent.glob('.' + args.output.name + '.failed-*'))
        self.assertEqual(len(backups), 1)
        self.assertTrue((backups[0]/'data/train.json').is_file())
        job = sft.prepare(args)
        self.assertEqual(sft.verify_job(job)['records'], 1)
        self.assertEqual(sft.read(args.output/'config.json')['dataset_dir'], str(args.output/'data'))
        before = job.read_bytes()
        with self.assertRaises(FileExistsError): sft.prepare(args)
        self.assertEqual(job.read_bytes(), before)

    def test_augmentation_partial_manifest_write_can_retry(self):
        from tests.test_fresh_protocol import FreshProtocol
        f = FreshProtocol(); f.setUp(); self.addCleanup(f.tearDown); self.addCleanup(f.doCleanups)
        output = f.data.root/'retry-augmentation'; original = protocol.atomic
        def fail(path, value):
            original(path, value)
            if Path(path).name == 'manifest.json': raise OSError('injected interruption')
        def prepare():
            return protocol.prepare(f.assets, f.tasks, f.config_file, output, benchmark_build=f.benchmark_build)
        with patch.object(protocol, 'atomic', side_effect=fail):
            with self.assertRaises(OSError): prepare()
        self.assertFalse(output.exists())
        result = prepare()
        self.assertEqual(protocol.verify(output)['protocol_hash'], result['protocol_hash'])

    def test_process_death_before_publish_does_not_block_retry(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td)/'prepared'
            code = 'from core.preparation import staged_directory; import os,sys\nwith staged_directory(sys.argv[1]) as p:\n (p/"partial").write_text("partial"); os._exit(23)\n'
            run = subprocess.run([sys.executable, '-c', code, str(target)])
            self.assertEqual(run.returncode, 23); self.assertFalse(target.exists())
            with staged_directory(target) as stage: (stage/'complete').write_text('ok')
            self.assertEqual((target/'complete').read_text(), 'ok')
            self.assertEqual(len(list(Path(td).glob('.prepared.preparing-*'))), 1)

    def test_pipeline_recovers_publish_before_journal_and_keeps_completed_stage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'run'; target = root/'gemini/image_sft'; marker = target/'job.json'
            upstream = root/'upstream.json'
            plan = [dict(name='prior_step', command=['prior'], markers=[str(upstream)], arm=None),
                    dict(name='gemini_image_prepare', command=['prepare', '--output', str(target)], markers=[str(marker)], arm=None)]
            config = pipeline.load_config(pipeline.REPO/'configs/pipeline.json')
            for k in ['cpu_python','sft_python','grpo_python','inference_python']: config[k] = sys.executable
            seen = []
            def first(command, **kwargs):
                seen.append(command[0])
                if command[0] == 'prior': upstream.write_text('upstream')
                else:
                    target.mkdir(parents=True); marker.write_text('prepared before crash')
                    raise KeyboardInterrupt('crash before journal commit')
                return subprocess.CompletedProcess(command, 0)
            def retry(command, **kwargs):
                seen.append(command[0]); target.mkdir(parents=True); marker.write_text('prepared again')
                return subprocess.CompletedProcess(command, 0)
            with patch.object(pipeline, 'steps', return_value=plan):
                with self.assertRaises(KeyboardInterrupt): pipeline.run(config, root, execute=True, runner=first)
                pipeline.run(config, root, execute=True, runner=retry)
            self.assertEqual(seen, ['prior','prepare','prepare'])
            self.assertEqual(upstream.read_text(), 'upstream')
            backups = list(target.parent.glob('.image_sft.interrupted-*'))
            self.assertEqual((backups[0]/'job.json').read_text(), 'prepared before crash')
            journal = json.loads((root/'pipeline.json').read_text())
            self.assertNotIn('preparing', journal)
            self.assertEqual(journal['status'], 'COMPLETE')

    def test_pending_preparation_with_training_artifacts_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td)/'image_sft'; (target/'outputs').mkdir(parents=True)
            weight = target/'outputs/adapter'; weight.write_text('trained weights')
            item = dict(name='gemini_image_prepare', command=['prepare','--output',str(target)])
            saved = dict(preparing=dict(stage=item['name'],output=str(target)), completed={})
            with self.assertRaisesRegex(ValueError, 'execution artifacts'):
                pipeline.recover_preparation(saved, [item])
            self.assertEqual(weight.read_text(), 'trained weights')

    def test_unowned_output_and_symlink_are_not_replaced(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); target = root/'prepared'; target.mkdir(); (target/'weights').write_text('keep')
            with self.assertRaises(FileExistsError):
                with staged_directory(target): self.fail('must not enter')
            link = root/'link'; link.symlink_to(target)
            with self.assertRaises(FileExistsError):
                with staged_directory(link): self.fail('must not enter')
            self.assertEqual((target/'weights').read_text(), 'keep')
