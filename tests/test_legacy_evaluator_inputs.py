"""Legacy zero-shot CLI binds the published task/query index and legacy CSV."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.evaluation import official_evaluator as evaluator


class LegacyEvaluatorInputs(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tasks = self.root / 'tasks.json'
        self.tasks.write_text(json.dumps({'results': [
            {'task_id': tid, 'split': split, 'data_meta_path': f'data_meta/task_{tid:04d}.json',
             'video_path': f'videos/{tid}.mp4', 'fps': 3.5}
            for tid, split in [(1, 'train'), (2, 'val'), (3, 'test')]]}))
        self.queries = self.root / 'queries.csv'
        self.queries.write_text('task_id,query_id,split\n1,1,train\n2,1,val\n2,2,val\n3,1,test\n')

    def parse(self, *args):
        with patch.object(sys, 'argv', ['eval', '--stage', 'prepare', '--data-root', str(self.root), *args]):
            return evaluator.parse_args()

    def test_default_and_explicit_splits_and_legacy_csv(self):
        args = self.parse()
        self.assertEqual(evaluator.split_role(args), 'official_validation')
        self.assertEqual(evaluator.load_runtime_split(args), {(2, '1'), (2, '2')})
        test = self.parse('--split', 'test')
        proof = evaluator.validate_runtime_split_contract(test, {(3, '1')}, 'test')
        self.assertEqual(proof['role'], 'indexed_test')
        self.assertEqual(proof['queries_index_sha256'], evaluator.file_sha256(self.queries))
        with self.assertRaisesRegex(ValueError, 'outside --split-file'):
            evaluator.validate_runtime_split_contract(test, {(2, '1')}, 'test')
        legacy = self.root / evaluator.OFFICIAL_VALIDATION_RELATIVE_PATH
        legacy.parent.mkdir(); legacy.write_text('task_id,query_id\n2,1\n')
        self.assertEqual(evaluator.load_runtime_split(self.parse()), {(2, '1')})
        self.assertEqual(evaluator.load_runtime_split(self.parse('--split-file', str(legacy))), {(2, '1')})
        self.assertIsNone(evaluator.load_runtime_split(self.parse('--allow-all')))
        self.queries.write_text(self.queries.read_text().replace('3,1,test', '3,1,val'))
        with self.assertRaisesRegex(ValueError, 'indexes disagree'):
            evaluator.load_runtime_split(test)

    def test_locations_and_fps_from_hf_task_index(self):
        (self.root / 'data_meta').mkdir()
        (self.root / 'data_meta/task_0003.json').write_text(json.dumps(
            {'size': 21, 'start_frame': 0, 'frames': [{'width': 321, 'height': 123}]}))
        video = self.root / 'videos/3.mp4'
        video.parent.mkdir(); video.touch()
        row = json.loads(self.tasks.read_text())['results'][2]
        paths = {'data_root': self.root, 'data_meta_dir': self.root/'data_meta'}
        result = evaluator.build_video_metadata([3], paths, {3: row}, self.root, 6.0, [])[3]
        self.assertEqual((result.actual_video_path, result.fps), (str(video), 3.5))
        self.assertEqual((result.total_frames, result.width, result.height), (21, 321, 123))
