"""Raw-only supervision, GT isolation and explicit decode boundary tests."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.data_preparation.benchmark import build_benchmark_inputs, materialize, read, verify_build
from core.evaluation import official_evaluator as official
from core.data_preparation.provenance import BATCHES


class RawBenchmarkInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.raw = self.root/'raw'
        for sub in ['annotations', 'data_meta']:
            (self.raw/sub).mkdir(parents=True)
        self.tasks = self.root/'tasks.json'
        labels = []
        for lid, name in [(51, 'object_ready'), (52, 'object_actionable'), (53, 'object_infeasible'), (54, 'query')]:
            labels.append({'id': lid, 'name': name, 'attributes': [{'id': aid, 'name': attr} for aid, attr in [(101, 'query_id'), (102, 'object_id'), (103, 'query_text')]]})
        self.write(self.raw/'labels.json', {'results': labels})
        self.task_rows = []
        for tid, split in [(1, 'train'), (2, 'val'), (3, 'test')]:
            self.task_rows.append({'task_id': tid, 'split': split, 'video_path': f'videos/{tid}.mp4', 'fps': 6., 'frames': 1000, 'width': 100, 'height': 80})
            self.write(self.raw/f'data_meta/task_{tid}.json', {'size': 1000, 'start_frame': 0, 'stop_frame': 999,
                'frames': [{'width': 100, 'height': 80}], 'deleted_frames': []})
            self.write(self.raw/f'annotations/task_{tid}.json', {'tags': [self.tag('1', 40)], 'tracks': [self.track(1, shapes=[self.shape(1, 0), self.shape(2, 40)])], 'shapes': []})
        self.write(self.tasks, {'results': self.task_rows})
        self.provenance=self.raw/'annotation_provenance'
        self.provenance.mkdir()
        self.provenance_task={'schema_version':1,'task_id':1,'dataset_source':'synthetic',
            'construction_group':'legacy_human',
            'batches':[{'name':name,'priority':i,'anchors':[],'trajectories':[]} for i,name in enumerate(BATCHES)],
            'human_full_tracks':[]}
        self.save_provenance()

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    @staticmethod
    def attrs(qid='1', oid='o1', text=None):
        result = [{'spec_id': 101, 'value': qid}, {'spec_id': 102, 'value': oid}]
        if text is not None:
            result.append({'spec_id': 103, 'value': text})
        return result

    def tag(self, qid, frame):
        return {'id': 'q'+qid, 'frame': frame, 'label_id': 54, 'attributes': self.attrs(qid=qid, text='Find a usable pot')}

    @staticmethod
    def shape(sid, frame, bbox=(1, 2, 21, 22), **kw):
        return {'id': sid, 'frame': frame, 'type': 'rectangle', 'points': list(bbox), 'outside': False, 'occluded': False, **kw}

    def track(self, tid, qid='1', oid='o1', lid=51, shapes=None):
        return {'id': tid, 'label_id': lid, 'attributes': self.attrs(qid, oid), 'shapes': shapes or []}

    def build(self, name='build', **kw):
        output = self.root/name
        return output, build_benchmark_inputs(self.raw, self.tasks, output, **kw)

    def save_provenance(self):
        path=self.provenance/'task_1.json'
        self.write(path,self.provenance_task)
        self.write(self.provenance/'manifest.json',{'schema_version':1,'kind':'raw_annotation_provenance',
            'status':'COMPLETE','batch_inventory':[{'name':name,'priority':i} for i,name in enumerate(BATCHES)],
            'tasks':[{'task_id':1,'path':'task_1.json','sha256':hashlib.sha256(path.read_bytes()).hexdigest()}]})

    def test_raw_only_schema_split_isolation_multi_gt_and_projection(self):
        output, manifest = self.build()
        self.assertEqual(manifest['counts']['frame_sft_train'], 1)
        self.assertEqual(manifest['counts']['grpo_train'], 1)
        target = read(output/'sft_targets.json')[0]
        self.assertEqual(target['frame_id'], 'F000')
        self.assertEqual(target['legal_frame_ids'], ['F000', 'F031'])
        native = json.loads((output/'grpo_train.jsonl').read_text().strip())
        bundle = json.loads(native['answer'])
        self.assertEqual([b['frame_idx'] for b in bundle['gt_slot']['tracks'][0]['boxes']], [0, 40])
        self.assertEqual(bundle['task_id'], 1)
        self.assertEqual(read(output/'eval/val.json')[0]['task_id'], 2)
        self.assertEqual(read(output/'eval/test.json')[0]['task_id'], 3)
        self.assertEqual(len(read(output/'inference/test_all.json')), 3)
        self.assertEqual(len(read(output/'inference/test_positive.json')), 1)
        for row in read(output/'inference/test_all.json'):
            self.assertEqual(set(row), {'record_id', 'task_id', 'query_id', 'target_category', 'query', 'manifest'})
            self.assertNotIn('gt_slot', json.dumps(row))
        self.assertFalse(manifest['pixels_loaded'])
        self.assertEqual(manifest['model_calls'], 0)
        self.assertEqual(verify_build(output)['counts'], manifest['counts'])

    def test_task_subset_uses_the_original_indexes_and_records_partial_coverage(self):
        output, manifest = self.build(task_ids=[1, 3], splits=['train', 'test'])
        self.assertEqual(manifest['parameters']['task_ids'], [1, 3])
        self.assertFalse(manifest['parameters']['complete_splits'])
        self.assertEqual(verify_build(output)['counts']['frame_sft_train'], 1)
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.build('wrong-split', task_ids=[2], splits=['test'])

    def test_geometry_quality_then_midpoint_and_slot_rank(self):
        annotation = {'tags': [self.tag('1', 4)], 'tracks': [
            self.track('z', shapes=[self.shape(1, 4, bbox=(0,0,90,70), occluded=True)]),
            self.track('a', shapes=[self.shape(3, 0), self.shape(4, 3)]),
            self.track('b', shapes=[self.shape(5, 3)])], 'shapes': []}
        self.write(self.raw/'annotations/task_1.json', annotation)
        output, _ = self.build(splits=['train'])
        target = read(output/'sft_targets.json')[0]
        self.assertEqual((target['original_frame_idx'], target['track_id']), (0, 'a'))
        self.assertFalse(target['occluded'])
        # Occlusion/gaps remain legal GT; only the representative prefers clarity.
        self.assertEqual(target['legal_frame_ids'], ['F000', 'F003', 'F004'])

    def test_geometry_outlier_is_legal_but_not_representative(self):
        annotation = {'tags': [self.tag('1', 4)], 'tracks': [self.track('one', shapes=[
            self.shape(1, 0), self.shape(2, 1), self.shape(3, 2, bbox=(0,0,99,79)),
            self.shape(4, 3), self.shape(5, 4)])], 'shapes': []}
        self.write(self.raw/'annotations/task_1.json', annotation)
        output, _ = self.build(splits=['train'])
        target = read(output/'sft_targets.json')[0]
        self.assertEqual(len(target['legal_frame_ids']), 5)
        self.assertNotEqual(target['original_frame_idx'], 2)
        self.assertFalse(target['geometry_selection']['historical_anchor_used'])

    def test_raw_human_anchor_is_preferred_without_old_target_table(self):
        self.write(self.raw/'annotations/task_1.json',{'tags':[self.tag('1',4)],
            'tracks':[self.track('t',shapes=[self.shape(1,0),self.shape(2,3)])],'shapes':[]})
        batch=self.provenance_task['batches'][0]
        batch['anchors']=[{'query_id':'1','object_id':'o1','category':'Ready','frame':3,
            'bbox':[1,2,21,22],'anchor_origin':'shape'}]
        batch['trajectories']=[{'query_id':'1','object_id':'o1','category':'Ready','frame':frame,
            'bbox':[1,2,21,22],'source':'manual_anchor' if frame==3 else 'sam31'} for frame in [0,3]]
        self.save_provenance()
        output,_=self.build(splits=['train'])
        target=read(output/'sft_targets.json')[0]
        self.assertEqual(target['original_frame_idx'],3)
        self.assertEqual(target['geometry_selection']['frame_origin'],'human_manual_anchor')
        self.assertTrue(target['geometry_selection']['historical_anchor_used'])
        self.assertEqual(target['category'],'READY')
        self.assertEqual(target['task_id'],1)
        self.assertTrue(Path(target['image_path']).is_absolute())

    def test_historical_object_id_remap_uses_frame_geometry(self):
        self.write(self.raw/'annotations/task_1.json',{'tags':[self.tag('1',4)],
            'tracks':[self.track('t',oid='new-id',shapes=[self.shape(1,0),self.shape(2,3)])],'shapes':[]})
        self.provenance_task['batches'][0]['trajectories']=[{'query_id':'1','object_id':'old-id',
            'category':'Ready','frame':frame,'bbox':[1,2,21,22],
            'source':'manual_anchor' if frame==3 else 'sam31'} for frame in [0,3]]
        self.save_provenance()
        output,_=self.build(splits=['train'])
        target=read(output/'sft_targets.json')[0]
        self.assertEqual(target['object_id'],'new-id')
        self.assertEqual(target['original_frame_idx'],3)
        self.assertEqual(target['geometry_selection']['frame_origin'],'human_manual_anchor')

    def test_post_sam_human_correction_is_rebuilt_from_full_trajectory(self):
        self.write(self.raw/'annotations/task_1.json',{'tags':[self.tag('1',4)],
            'tracks':[self.track('t',shapes=[self.shape(1,0),self.shape(2,3,bbox=(3,2,23,22))])],'shapes':[]})
        self.provenance_task['batches'][0]['trajectories']=[{'query_id':'1','object_id':'o1',
            'category':'Ready','frame':frame,'bbox':[1,2,21,22],'source':'sam31'} for frame in [0,3]]
        self.save_provenance()
        output,_=self.build(splits=['train'])
        target=read(output/'sft_targets.json')[0]
        self.assertEqual(target['original_frame_idx'],3)
        self.assertEqual(target['geometry_selection']['frame_origin'],'human_modified_after_sam31')

    def test_generated_terra_additional_anchor_is_separate_trusted_condition(self):
        self.write(self.raw/'annotations/task_1.json',{'tags':[self.tag('1',4)],
            'tracks':[self.track('t',shapes=[self.shape(1,1),self.shape(2,4)])],'shapes':[]})
        self.provenance_task['construction_group']='generated_nonkitchen'
        batch=self.provenance_task['batches'][0]
        batch['anchors']=[{'query_id':'1','object_id':'o1','category':'Ready','frame':4,
            'bbox':[1,2,21,22],'anchor_origin':'shape'}]
        batch['trajectories']=[{'query_id':'1','object_id':'o1','category':'Ready','frame':frame,
            'bbox':[1,2,21,22],'source':'manual_anchor' if frame==4 else 'sam31'} for frame in [1,4]]
        self.save_provenance()
        output,_=self.build(splits=['train'],frame_cap=2)
        proof=read(output/'sft_targets.json')[0]['geometry_selection']
        self.assertFalse(proof['four_trusted_conditions'][2])
        self.assertTrue(proof['four_trusted_conditions'][3])
        self.assertEqual(proof['candidate_group'],'trusted_evidence')

    def test_full_human_origin_requires_explicit_declaration(self):
        self.provenance_task['human_full_tracks']=[{'task_id':'1','query_id':'1','category':'Ready',
            'object_id':'o1','track_id':'1','revised_track_provenance':'human_full_track_without_sam31'}]
        self.save_provenance()
        output,_=self.build(splits=['train'])
        proof=read(output/'sft_targets.json')[0]['geometry_selection']
        self.assertTrue(proof['full_human_annotation_declared'])
        self.assertIn('human_full_track_without_sam31',proof['trusted_source_labels'])

    def test_standalone_gt_never_borrows_a_historical_sam_track(self):
        shapes=[{'label_id':51,**self.shape(i,frame,attributes=self.attrs('1','o1'))}
                for i,frame in [(1,0),(2,3)]]
        self.write(self.raw/'annotations/task_1.json',{'tags':[self.tag('1',4)],'tracks':[],'shapes':shapes})
        self.provenance_task['batches'][0]['trajectories']=[{'query_id':'1','object_id':'o1',
            'category':'Ready','frame':frame,'bbox':[1,2,21,22],
            'source':'manual_anchor' if frame==3 else 'sam31'} for frame in [0,3]]
        self.save_provenance()
        output,_=self.build(splits=['train'])
        target=read(output/'sft_targets.json')[0]
        self.assertEqual(target['original_frame_idx'],0)
        self.assertEqual(target['geometry_selection']['frame_origin'],'unresolved_no_historical_frame')
        self.assertFalse(target['geometry_selection']['historical_anchor_used'])

    def test_missing_history_is_not_guessed_as_full_human_annotation(self):
        output,_=self.build(splits=['train'])
        proof=read(output/'sft_targets.json')[0]['geometry_selection']
        self.assertFalse(proof['full_human_annotation_declared'])
        self.assertEqual(proof['frame_origin'],'unresolved_no_historical_frame')

    def test_target_follows_geometry_across_query_and_track_identities(self):
        tags, tracks = [], []
        good, bad = [3, 4, 22, 23], [0, 0, 100, 80]
        for qid, track_id in [('7', 304), ('9', 306)]:
            tags.append(self.tag(qid, 40))
            tracks.append(self.track(track_id, qid=qid, shapes=[
                self.shape(1, 0, bbox=bad), self.shape(2, 40, bbox=good)]))
        annotation = {'tags': tags, 'tracks': tracks, 'shapes': []}

        def targets(name):
            self.write(self.raw/'annotations/task_1.json', annotation)
            output, _ = self.build(name, splits=['train'])
            rows = read(output/'sft_targets.json')
            return {r['query_id']: (r['original_frame_idx'], r['bbox_pixel']) for r in rows}

        self.assertEqual(targets('first'), {'7': (40, good), '9': (40, good)})
        tracks[0]['shapes'][0]['points'] = good
        tracks[0]['shapes'][1]['points'] = bad
        self.assertEqual(targets('revised'), {'7': (0, good), '9': (40, good)})

    def test_provenance_refuses_frozen_selected_targets_and_is_required(self):
        self.provenance_task['selected_frame']=40
        self.save_provenance()
        with self.assertRaisesRegex(ValueError,'preselected training-target'):
            self.build(splits=['train'])
        (self.provenance/'manifest.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.build(splits=['train'])

    def test_mutable_ids_standalone_future_outside_and_invalid_boxes(self):
        annotation = {'tags': [self.tag('1', 10), self.tag('2', 12)], 'tracks': [self.track(1, shapes=[
            self.shape(1, 0), self.shape(2, 3, attributes=self.attrs('2', 'new')),
            self.shape(3, 11), self.shape(4, 4, outside=True), self.shape(5, 5, bbox=(3,2,1,4))])],
            'shapes': [{'label_id': 52, **self.shape(6, 10, attributes=self.attrs('1', 'standalone'))}]}
        self.write(self.raw/'annotations/task_1.json', annotation)
        output, _ = self.build(splits=['train'])
        rows = read(output/'eval/train.json')
        q1 = next(r for r in rows if r['query_id']=='1' and r['target_category']=='READY')
        q2 = next(r for r in rows if r['query_id']=='2')
        self.assertEqual([b['frame_idx'] for t in q1['gt_slot']['tracks'] for b in t['boxes']], [0])
        self.assertEqual(q1['gt_slot']['num_gt_boxes_excluded_by_context'], 1)
        self.assertEqual(q2['gt_slot']['tracks'][0]['gt_object_id'], 'new')
        self.assertEqual([b['frame_idx'] for t in q2['gt_slot']['tracks'] for b in t['boxes']], [3])
        standalone = next(r for r in rows if r['target_category']=='ACTIONABLE')
        self.assertEqual(standalone['gt_slot']['tracks'][0]['source_type'], 'standalone_shape_group')

    def test_short_prefix_allgt_unreachable_and_missing_categories(self):
        annotation = {'tags': [self.tag('1', 0), self.tag('2', 900)], 'tracks': [
            self.track(1, shapes=[self.shape(1, 0)]), self.track(2, qid='2', shapes=[self.shape(2, 0)])], 'shapes': []}
        self.write(self.raw/'annotations/task_1.json', annotation)
        output, manifest = self.build(splits=['train'])
        self.assertEqual(manifest['counts']['train']['positive_slots'], 2)
        self.assertEqual(manifest['counts']['train']['reachable_positive_slots'], 1)
        self.assertEqual(manifest['counts']['frame_sft_train'], 1)
        self.assertEqual(manifest['counts']['grpo_train'], 0)
        self.assertEqual(manifest['excluded_by_reason']['positive_unreachable'], 1)
        self.assertEqual(manifest['excluded_by_reason']['all_provided_frames_are_GT'], 1)
        requests = read(output/'frame_requests.json')[0]['frames']
        indices = [r['original_frame_idx'] for r in requests]
        self.assertIn(91, indices)  # 900 - 135*6 + 1; inclusive query endpoint.
        self.assertIn(900, indices)
        self.assertEqual(read(output/'sft_targets.json')[0]['frame_id'], 'F000')

    def test_source_and_output_drift_rejected(self):
        output, _ = self.build(splits=['train'])
        original = (self.raw/'annotations/task_1.json').read_text()
        (self.raw/'annotations/task_1.json').write_text(original+' ')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            verify_build(output)
        (self.raw/'annotations/task_1.json').write_text(original)
        with (output/'frame_sft_train.json').open('a') as stream:
            stream.write(' ')
        with self.assertRaisesRegex(ValueError, 'Generated benchmark input changed'):
            verify_build(output)

    def test_train_selection_never_opens_val_test_annotations(self):
        (self.raw/'annotations/task_2.json').unlink()
        (self.raw/'annotations/task_3.json').unlink()
        output, manifest = self.build(splits=['train'])
        self.assertEqual(set(manifest['counts']) & {'val','test'}, set())
        self.assertNotIn('task_2.json', '\n'.join(manifest['source_hashes']))
        self.assertTrue((output/'grpo_train.jsonl').exists())

    def test_all_queries_are_kept_for_each_selected_split(self):
        annotation = {'tags': [self.tag(str(i), i*5) for i in range(1,8)], 'tracks': [], 'shapes': []}
        self.write(self.raw/'annotations/task_1.json', annotation)
        output, manifest = self.build(splits=['train'])
        self.assertTrue(manifest['parameters']['complete_splits'])
        self.assertEqual(manifest['counts']['train']['queries'], 7)

    def test_deleted_sampling_frame_and_bad_split_fail(self):
        meta = read(self.raw/'data_meta/task_1.json')
        meta['deleted_frames'] = [0]
        self.write(self.raw/'data_meta/task_1.json', meta)
        with self.assertRaisesRegex(ValueError, 'sampling hits unavailable'):
            self.build(splits=['train'])
        self.task_rows[0]['split'] = 'unknown'
        self.write(self.tasks, {'results': self.task_rows})
        with self.assertRaisesRegex(ValueError, 'invalid explicit split'):
            self.build(splits=['train'])

    def test_materialize_is_separate_official_boundary_and_receipts_pngs(self):
        output, _ = self.build(splits=['train'])
        videos = self.root/'external'
        (videos/'videos').mkdir(parents=True)
        (videos/'videos/1.mp4').write_bytes(b'synthetic video bytes, never decoded')
        called = []
        class Extractor:
            def ensure_frames(self, request):
                called.append(request['task_id'])
                for frame in request['frames']:
                    path = Path(frame['path'])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'synthetic-png-'+str(frame['original_frame_idx']).encode())
            def close(self):
                called.append('closed')
        receipt = materialize(output, videos_root=videos, extractor_factory=Extractor)
        self.assertEqual(receipt['status'], 'COMPLETE')
        self.assertEqual(called, [1, 'closed'])
        self.assertEqual(len(receipt['frames']), 32)
        image = Path(next(iter(receipt['frames'])))
        image.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed cached frame'):
            materialize(output, videos_root=videos, extractor_factory=Extractor)

    def test_decode_failure_is_partial_and_explicit_root_required(self):
        output, _ = self.build(splits=['train'])
        with self.assertRaisesRegex(ValueError, 'Explicit local videos_root'):
            materialize(output)
        videos = self.root/'external'
        (videos/'videos').mkdir(parents=True)
        (videos/'videos/1.mp4').write_bytes(b'fake')
        class BrokenExtractor:
            def ensure_frames(self, request):
                path = Path(request['frames'][0]['path'])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'one real output from failed synthetic decoder')
                raise RuntimeError('decode failed')
            def close(self):
                pass
        with self.assertRaisesRegex(RuntimeError, 'decode failed'):
            materialize(output, videos_root=videos, extractor_factory=BrokenExtractor)
        receipt = read(output/'materialized.json')
        self.assertEqual(receipt['status'], 'PARTIAL')
        self.assertEqual(len(receipt['frames']), 1)

    def test_new_rows_are_accepted_by_real_multigt_evaluator(self):
        annotation = read(self.raw/'annotations/task_3.json')
        annotation['tracks'].extend([self.track(2, lid=52, shapes=[self.shape(3, 0)]),
                                     self.track(3, lid=53, shapes=[self.shape(4, 40)])])
        self.write(self.raw/'annotations/task_3.json', annotation)
        output, _ = self.build(splits=['test'])
        repo = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo/'tools'))
        from evaluate_dual_adapter import evaluate
        rows = read(output/'eval/test.json')
        predictions = [{'record_id': r['record_id'], 'raw_output': '{"prediction":null}',
            'first_output': '{"frame_id":null}'} for r in rows]
        metrics, values = evaluate(rows, predictions)
        self.assertEqual(len(values), 3)
        self.assertEqual(metrics['frame_GT_hit_rate'], 0)

    def test_real_cli_plan_has_no_extractor_no_api_and_no_media(self):
        output = self.root/'cli'
        repo = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, str(repo/'tools/build_benchmark_inputs.py'), '--mode', 'plan',
            '--benchmark-root', str(self.raw), '--tasks', str(self.tasks), '--output', str(output), '--splits', 'test'],
            check=True, text=True, capture_output=True, env={'PATH': '/usr/bin:/bin'})
        self.assertEqual(json.loads(result.stdout)['model_calls'], 0)
        self.assertFalse((output/'media').exists())
        self.assertEqual(len(read(output/'inference/test_all.json')), 3)


if __name__ == '__main__':
    unittest.main()
