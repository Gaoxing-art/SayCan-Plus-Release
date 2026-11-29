"""Exercise real spawned CPU workers; no model, CUDA or API is used."""
import collections
import subprocess
import sys
import fcntl
import json
from pathlib import Path
import tempfile
import time
import unittest
from core.inference.parallel import partition, merge, run_workers


def cpu_worker(settings, rows, device, output):
    if settings.get('fail') and device == '1':
        raise RuntimeError('injected worker failure')
    if device == '0': time.sleep(0.1)
    output.write_text(json.dumps([dict(record_id=r['record_id'], device=device) for r in reversed(rows)]))


def retry_worker(settings, rows, device, output):
    with (Path(settings['folder']) / (device + '.calls')).open('a') as log:
        log.write('called\n')
    if device == '1' and Path(settings['fail_marker']).exists():
        time.sleep(0.4)
        output.write_text(json.dumps([dict(record_id=rows[0]['record_id'])]))
        raise RuntimeError('injected interruption after a partial shard')
    output.write_text(json.dumps([dict(record_id=r['record_id']) for r in rows]))


class ParallelInference(unittest.TestCase):
    def rows(self, n): return [dict(record_id=str(i)) for i in range(n)]

    def test_eight_gpus_have_three_independent_workers_and_exact_coverage(self):
        rows = self.rows(1151); plan = partition(rows, list(map(str, range(8))), 3)
        self.assertEqual(collections.Counter(d for d, _ in plan), {str(i):3 for i in range(8)})
        ids = [r['record_id'] for _, part in plan for r in part]
        self.assertEqual(len(ids), len(set(ids))); self.assertEqual(set(ids), {r['record_id'] for r in rows})
        self.assertLessEqual(max(len(part) for _, part in plan)-min(len(part) for _, part in plan), 1)

    def test_inference_and_scoring_select_same_positive_prefix(self):
        from core.inference.dual_adapter import worker_input
        from tests.test_contracts import synthetic_row
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            records = [synthetic_row(task=i) for i in range(3)]
            inputs, scores = folder/'inputs.json', folder/'rows.json'
            predictions, output = folder/'predictions.json', folder/'metrics.json'
            inputs.write_text(json.dumps([worker_input(r) for r in records]))
            scores.write_text(json.dumps(records))
            predictions.write_text(json.dumps([dict(record_id=r['record_id'], first_output='',
                                                   raw_output='') for r in records[:2]]))
            inference = [sys.executable, str(root/'tools/infer_dual_adapter.py'),
                         '--inputs', str(inputs), '--check-only', '--limit']
            result = subprocess.run(inference + ['2'], text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)['records'], 2)
            for value in ('0', '4'):
                result = subprocess.run(inference + [value], text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
            scoring = [sys.executable, str(root/'tools/evaluate_dual_adapter.py'), '--rows',
                       str(scores), '--predictions', str(predictions), '--output', str(output)]
            result = subprocess.run(scoring, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            subprocess.run(scoring + ['--limit', '2'], text=True, capture_output=True, check=True)
            report = json.loads(output.read_text())
            self.assertEqual(report['metrics']['scope'], dict(selection='ordered_prefix', records=2, source_records=3))
            self.assertEqual([r['record_id'] for r in report['records']], [r['record_id'] for r in records[:2]])

    def test_small_sample_uses_each_gpu_before_a_second_worker(self):
        devices = [str(i) for i in range(8)]
        shards = partition(self.rows(8), devices, 3)
        self.assertEqual([device for device, _ in shards], devices)
        self.assertEqual([len(part) for _, part in shards], [1] * 8)

    def test_spawned_workers_merge_in_original_input_order(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)/'predictions.json'; rows = self.rows(17)
            result = run_workers(rows, ['0','1'], 3, output, cpu_worker, {})
            self.assertEqual(result['workers'], 6)
            self.assertEqual([r['record_id'] for r in json.loads(output.read_text())], [r['record_id'] for r in rows])

    def test_failed_worker_never_publishes_partial_predictions(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)/'predictions.json'
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                run_workers(self.rows(10), ['0','1'], 1, output, cpu_worker, {'fail':True})
            self.assertFalse(output.exists()); self.assertTrue(output.with_suffix('.workers').is_dir())

    def test_missing_duplicate_and_unexpected_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'shard.json'
            for ids in [['0'],['0','0'],['0','2']]:
                path.write_text(json.dumps([dict(record_id=x) for x in ids]))
                with self.assertRaises(ValueError): merge(self.rows(2), [path])

    def test_retry_reuses_complete_shards_and_recomputes_interrupted_shards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); output = root/'predictions.json'; marker = root/'fail'
            marker.touch(); settings = dict(folder=td, fail_marker=str(marker))
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                run_workers(self.rows(10), ['0','1'], 1, output, retry_worker, settings,
                            run_context={'model_sha256':'fixture-model'})
            self.assertFalse(output.exists())
            marker.unlink()
            result = run_workers(self.rows(10), ['0','1'], 1, output, retry_worker, settings,
                                 run_context={'model_sha256':'fixture-model'})
            self.assertEqual(result['resumed_workers'], 1)
            self.assertEqual((root/'0.calls').read_text().count('called'), 1)
            self.assertEqual((root/'1.calls').read_text().count('called'), 2)
            self.assertEqual([r['record_id'] for r in json.loads(output.read_text())],
                             [str(i) for i in range(10)])

    def test_retry_rejects_changed_inputs_and_completed_shards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); output = root/'predictions.json'; marker = root/'fail'
            marker.touch(); settings = dict(folder=td, fail_marker=str(marker))
            with self.assertRaises(RuntimeError):
                run_workers(self.rows(10), ['0','1'], 1, output, retry_worker, settings,
                            run_context={'model':'one'})
            with self.assertRaisesRegex(ValueError, 'changed'):
                run_workers(self.rows(10), ['0','1'], 1, output, retry_worker, settings,
                            run_context={'model':'two'})
            self.assertEqual(json.loads(output.with_suffix('.lineage.json').read_text()),
                             {'model':'one'})
            with self.assertRaisesRegex(ValueError, 'changed'):
                run_workers(self.rows(11), ['0','1'], 1, output, retry_worker, settings,
                            run_context={'model':'one'})
            shard = output.with_suffix('.workers')/'0.json'
            shard.write_text(shard.read_text()+' ')
            with self.assertRaisesRegex(ValueError, 'shard changed'):
                run_workers(self.rows(10), ['0','1'], 1, output, retry_worker, settings,
                            run_context={'model':'one'})

    def test_concurrent_attempt_does_not_overwrite_lineage(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)/'predictions.json'
            lineage = output.with_suffix('.lineage.json')
            lineage.write_text(json.dumps({'model':'running'}))
            with output.with_suffix('.workers.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, 'already running'):
                    run_workers(self.rows(2), ['0'], 1, output, cpu_worker, {},
                                run_context={'model':'other'})
            self.assertEqual(json.loads(lineage.read_text()), {'model':'running'})
            self.assertFalse(output.exists())

    def test_invalid_worker_counts_devices_and_input_ids_are_rejected(self):
        for devices, workers in [([],3),(['0','0'],3),(['0'],0),(['0'],True)]:
            with self.assertRaises(ValueError): partition(self.rows(3), devices, workers)
        with self.assertRaises(ValueError): partition([{'record_id':'x'}]*2, ['0'], 3)
