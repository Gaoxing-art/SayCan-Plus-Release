"""Canonical Image/Frame SFT agreement from raw annotation-origin evidence only."""
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from core.augmentation import dataset, naming, pipeline, protocol
from core.data_preparation import benchmark
from tests import test_raw_benchmark_inputs as raw_fixture


REPO = Path(__file__).resolve().parents[1]


class PNGExtractor:
    """CPU pixels encode source frame identity; this never decodes a video."""
    def ensure_frames(self, request):
        for frame in request['frames']:
            image = Path(frame['path'])
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (frame['width'], frame['height']), (frame['original_frame_idx'], 30, 50)).save(image)

    def close(self):
        pass


class CanonicalFixture:
    """Real builders/receipts; local Qwen output and decoded pixels are explicit fakes."""
    def __init__(self, case, image_size=(100,80), multiple_donors=False):
        from tests.test_fresh_pipeline import FakeNamer
        self.raw = raw_fixture.RawBenchmarkInputs()
        self.raw.setUp()
        case.addCleanup(self.raw.tearDown)
        self.root = self.raw.root
        self.assets = self.root / 'assets'
        (self.assets / 'data').mkdir(parents=True)
        self.raw.raw.rename(self.assets / 'data/benchmark')
        self.raw.raw = self.assets / 'data/benchmark'
        self.raw.provenance = self.raw.raw / 'annotation_provenance'
        for task in self.raw.task_rows:
            task['width'],task['height']=image_size
            meta=self.raw.raw/f"data_meta/task_{task['task_id']}.json"
            value=benchmark.read(meta)
            value['frames'][0].update(width=image_size[0],height=image_size[1])
            self.raw.write(meta,value)
        for task in self.raw.task_rows:
            task['annotation_path'] = f"annotations/task_{task['task_id']}.json"
            task['data_meta_path'] = f"data_meta/task_{task['task_id']}.json"
        self.raw.write(self.raw.tasks, {'results': self.raw.task_rows})
        self.raw.write(self.raw.raw / 'annotations/task_1.json', {
            'tags': [self.raw.tag('1', 4)], 'shapes': [], 'tracks': [
                self.raw.track('ready-track', oid='o1', shapes=[
                    self.raw.shape(1, 0, bbox=(1, 2, 41, 42)), self.raw.shape(2, 3)]),
                self.raw.track('donor-track', oid='o2', lid=52, shapes=[
                    self.raw.shape(3, 4, bbox=(40, 5, 60, 25))]) ]})
        if multiple_donors:
            annotation=self.raw.raw/'annotations/task_1.json'
            value=benchmark.read(annotation)
            value['tracks'].append(self.raw.track('other-donor-track',oid='o2',lid=52,
                shapes=[self.raw.shape(4,2,bbox=(41,6,61,26))]))
            self.raw.write(annotation,value)
        batch = self.raw.provenance_task['batches'][0]
        batch['anchors'] = [dict(query_id='1', object_id='o1', category='Ready', frame=3,
                                 bbox=[1, 2, 21, 22], anchor_origin='shape')]
        batch['trajectories'] = [dict(query_id='1', object_id='o1', category='Ready', frame=frame,
            bbox=box, source='manual_anchor' if frame == 3 else 'sam31')
            for frame, box in [(0, [1, 2, 41, 42]), (3, [1, 2, 21, 22])]]
        self.raw.save_provenance()
        with (self.raw.tasks.parent / 'queries.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['task_id', 'query_id', 'scene', 'split'])
            writer.writerow([1, '1', 'Kitchen', 'train'])
        self.videos = self.root / 'external-videos'
        (self.videos / 'videos').mkdir(parents=True)
        (self.videos / 'videos/1.mp4').write_bytes(b'CPU fixture; never decoded')
        for task in self.raw.task_rows:
            task['annotation_path'] = f"annotations/task_{task['task_id']}.json"
            task['data_meta_path'] = f"data_meta/task_{task['task_id']}.json"
            task['video_bytes'] = (self.videos / 'videos/1.mp4').stat().st_size
        self.raw.write(self.raw.tasks, {'results': self.raw.task_rows})
        self.build = self.root / 'benchmark-build'
        benchmark.build_benchmark_inputs(self.raw.raw, self.raw.tasks, self.build, splits=['train'])
        benchmark.materialize(self.build, videos_root=self.videos, extractor_factory=PNGExtractor)
        model = self.root / 'metadata-only-qwen-model'
        model.mkdir()
        protocol.atomic(model / 'config.json', dict(model_type='qwen3_5',
            architectures=['Qwen3_5ForConditionalGeneration'], text_config=dict(naming.EXPECTED_TEXT_CONFIG)))
        (model / 'model.safetensors').write_bytes(b'x')
        config = protocol.read(REPO / 'configs/augmentation/fresh.json')
        config['naming'].update(python=sys.executable, model_path=str(model))
        config['seed'] = 17
        config['active_verifiers'] = ['gemini']
        config_path = self.root / 'fresh.json'
        protocol.atomic(config_path, config)
        self.run = self.root / 'study'
        self.manifest = protocol.prepare(self.assets, self.raw.tasks, config_path, self.run,
                                         benchmark_build=self.build)
        cv2 = ModuleType('cv2')
        cv2.CAP_PROP_FRAME_COUNT = 7
        cv2.VideoCapture = lambda _: SimpleNamespace(get=lambda _: 1000, release=lambda: None)
        with patch.dict(sys.modules, {'cv2': cv2}), \
             patch('core.evaluation.official_evaluator.FrameExtractor', PNGExtractor):
            pipeline.materialize(self.run, self.videos)
        self.namer = FakeNamer()
        pipeline.run(self.run, execute=True, stage='naming', namer=self.namer)
        self.named, excluded = naming.load_names(self.run, self.manifest, pipeline.load_media(self.run))
        case.assertEqual(excluded, [])

    def augment(self):
        from tests.test_fresh_pipeline import FakeBackend, FakeReviewer
        reviewer, backend = FakeReviewer(), FakeBackend(self.run)
        result = pipeline.run(self.run, execute=True, reviewer=reviewer, backend=backend, namer=self.namer)
        return result, reviewer, backend

    def cli(self, output, *args, check=True):
        return subprocess.run([sys.executable, str(REPO / 'tools/build_fresh_augmentation_dataset.py'),
            '--run', str(self.run), '--output', str(output), *map(str, args)],
            capture_output=True, text=True, check=check)


class CanonicalImageBase(unittest.TestCase):
    def setUp(self):
        self.fixture = CanonicalFixture(self)

    def test_real_raw_provenance_and_new_names_export_two_labels_on_each_frame_sft_target(self):
        f = self.fixture
        rows, audit = dataset.canonical_original_records(f.named, f.build)
        targets = benchmark.read(f.build / 'sft_targets.json')
        frames = benchmark.read(f.build / 'frame_sft_train.json')
        self.assertEqual(len(rows), 2 * len(targets))
        self.assertEqual(audit['exported_sources'], 2)
        self.assertEqual(audit['exclusions'], [])
        ready_name = next(r for r in f.named if r['category'] == 'READY')
        ready_target = next(r for r in targets if r['category'] == 'READY')
        self.assertEqual(ready_name['frame_index'], 3)  # Qwen sees the shared canonical Ready view
        self.assertEqual(ready_target['original_frame_idx'], 3)  # trusted annotation-origin representative
        self.assertEqual(ready_target['geometry_selection']['frame_origin'], 'human_manual_anchor')
        for index, (target, frame_row) in enumerate(zip(targets, frames)):
            fid = json.loads(frame_row['messages'][-1]['content'])['frame_id']
            shared_image = frame_row['images'][int(fid[1:])]
            self.assertEqual(rows[index * 2]['images'], [shared_image])
            self.assertEqual(rows[index * 2 + 1]['images'], [shared_image])
            self.assertEqual(shared_image, target['image_path'])
            self.assertEqual(rows[index * 2]['messages'][-1]['content'], 'cup')
            predicted = json.loads(rows[index * 2 + 1]['messages'][-1]['content'])['prediction']['bbox']
            expected = [round(v / (target['width'] if i % 2 == 0 else target['height']) * 1000,6)
                        for i, v in enumerate(target['bbox_pixel'])]
            self.assertEqual(predicted, expected)
        self.assertFalse(audit['historical_target_table_used'])
        self.assertTrue(audit['shared_Image_and_Frame_SFT_representatives'])

    def test_missing_build_or_decode_is_rejected_without_creating_an_export(self):
        f = self.fixture
        target = f.root / 'must-not-exist.json'
        result = f.cli(target, '--original-only', check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--benchmark-build is required', result.stderr)
        self.assertFalse(target.exists())
        (f.build / 'materialized.json').unlink()
        with self.assertRaises(FileNotFoundError):
            dataset.canonical_original_records(f.named, f.build)

    def test_original_grounding_numbers_keep_six_decimal_recipe_precision(self):
        f=CanonicalFixture(self,image_size=(1920,1080))
        rows,audit=dataset.canonical_original_records(f.named,f.build)
        ready=next(slot for slot in audit['base_slots'] if slot['category']=='READY')
        self.assertEqual(ready['bbox_norm1000'],[0.520833,1.851852,10.9375,20.37037])
        expected=json.dumps({'prediction':{'bbox':ready['bbox_norm1000']}},separators=(',',':'))
        self.assertEqual(rows[1]['messages'][-1]['content'],expected)

    def test_changed_canonical_pixels_are_rejected_even_though_naming_pixels_are_intact(self):
        f = self.fixture
        ready = next(r for r in benchmark.read(f.build / 'sft_targets.json') if r['category'] == 'READY')
        Image.new('RGB', (100, 80), 'red').save(ready['image_path'])
        # New noun cache still verifies, but that cannot authorize altered SFT pixels.
        naming.load_names(f.run, f.manifest, pipeline.load_media(f.run))
        with self.assertRaisesRegex(ValueError, 'image changed since decode'):
            dataset.canonical_original_records(f.named, f.build)

    def test_missing_name_is_an_explicit_exclusion_and_other_identity_cannot_supply_it(self):
        f = self.fixture
        donor = next(row for row in f.named if row['category'] == 'ACTIONABLE')
        for field, value in [('object_id', 'another-object'), ('query_id', 'another-query'),
                             ('task_id', 9), ('category', 'INFEASIBLE')]:
            wrong = copy.deepcopy(next(row for row in f.named if row['category'] == 'READY'))
            wrong[field] = value
            wrong['object_name'] = 'fork'
            rows, audit = dataset.canonical_original_records([donor, wrong], f.build)
            self.assertEqual(len(rows), 2)
            self.assertEqual(audit['exported_sources'], 1)
            self.assertEqual(len(audit['exclusions']), 1)
            self.assertEqual(audit['exclusions'][0]['reason'], 'no_valid_current_Qwen_name_for_selected_object')
            self.assertNotIn('fork', json.dumps(rows))

    def test_distinct_current_object_names_remain_bound_to_their_own_target(self):
        f = self.fixture
        named = copy.deepcopy(f.named)
        for item in named:
            item['object_name'] = 'cup' if item['object_id'] == 'o1' else 'spoon'
        rows, _ = dataset.canonical_original_records(named, f.build)
        self.assertEqual([rows[i]['messages'][-1]['content'] for i in [0, 2]], ['cup', 'spoon'])

    def test_annotation_revision_and_intention_mismatches_fail_before_export(self):
        f = self.fixture
        for field, value in [('annotation_sha256', '0' * 64), ('annotation_path', '../foreign.json'),
                             ('annotation_path', '/foreign.json')]:
            named = copy.deepcopy(f.named)
            named[0]['provenance'][field] = value
            with self.assertRaisesRegex(ValueError, 'different original annotations'):
                dataset.canonical_original_records(named, f.build)
        named = copy.deepcopy(f.named)
        named[0]['query_text'] = 'A different intention'
        with self.assertRaisesRegex(ValueError, 'intention differs'):
            dataset.canonical_original_records(named, f.build)

    def test_same_object_multiple_tracks_use_the_canonical_tracks_own_new_name(self):
        f=CanonicalFixture(self,multiple_donors=True)
        target=next(r for r in benchmark.read(f.build/'sft_targets.json') if r['category']=='ACTIONABLE')
        named=copy.deepcopy(f.named)
        donors=[row for row in named if row['category']=='ACTIONABLE']
        self.assertEqual(len(donors),2)
        self.assertEqual(len({row['object_id'] for row in donors}),1)
        for row in donors:
            row['object_name']='spoon' if row['provenance']['selected_track_id']==target['track_id'] else 'fork'
        rows,audit=dataset.canonical_original_records(named,f.build,naming_manifest=f.manifest)
        self.assertEqual(audit['exported_sources'],2)
        selected_slot=next(row for row in audit['base_slots'] if row['category']=='ACTIONABLE')
        self.assertEqual(selected_slot['selected_track_id'],target['track_id'])
        self.assertEqual(rows[2]['messages'][-1]['content'],'spoon')
        self.assertNotIn('fork',json.dumps(rows))
        keep=[row for row in named if row['category']=='READY' or row['provenance']['selected_track_id']!=target['track_id']]
        rows,audit=dataset.canonical_original_records(keep,f.build,naming_manifest=f.manifest)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit['exclusions'][0]['reason'],'no_valid_current_Qwen_name_for_selected_track')
        self.assertEqual(audit['exclusions'][0]['selected_track_id'],target['track_id'])
        self.assertNotIn('fork',json.dumps(rows))

    def test_overlapping_tracks_duplicate_tracks_and_trackless_ambiguity_fail_closed(self):
        f=self.fixture
        source=copy.deepcopy(next(row for row in f.named if row['category']=='ACTIONABLE'))
        duplicate=copy.deepcopy(source);duplicate['id']+='-duplicate'
        with self.assertRaisesRegex(ValueError,'Overlapping|duplicated'):
            dataset.canonical_original_records([source,duplicate],f.build)
        duplicate['track_ids']=['another-track'];duplicate['provenance']['selected_track_id']='another-track'
        source['track_ids'].append('another-track')
        with self.assertRaisesRegex(ValueError,'Overlapping|duplicated'):
            dataset.canonical_original_records([source,duplicate],f.build)
        for row in [source,duplicate]:
            row.pop('track_ids');row['provenance'].pop('selected_track_id')
        with self.assertRaisesRegex(ValueError,'Ambiguous|missing'):
            dataset.canonical_original_records([source,duplicate],f.build)
        rows,audit=dataset.canonical_original_records([source],f.build)
        self.assertEqual((len(rows),audit['exported_sources']),(2,1))
        with self.assertRaisesRegex(ValueError,'Ambiguous|missing'):
            dataset.canonical_original_records([source],f.build,naming_manifest=f.manifest)


if __name__ == '__main__':
    unittest.main()
