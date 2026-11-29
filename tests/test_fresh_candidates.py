"""Raw-source identity, causality and isolation checks without media or models."""
import copy
import csv
import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from core.augmentation.candidates import build_candidates


class FreshCandidates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root/'annotations').mkdir()
        (self.root/'data_meta').mkdir()
        self.tasks = self.root/'tasks.json'
        self.save(self.tasks, {'results': [dict(task_id=1, split='train', width=100, height=80),
                                           dict(task_id=2, split='val'), dict(task_id=3, split='test')]})
        with (self.root/'queries.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['task_id','query_id','scene','split'])
            writer.writeheader()
            writer.writerows([dict(task_id=1,query_id=qid,scene='Kitchen',split='train') for qid in ['q1','q2']])
        # Synthetic IDs intentionally differ from the paper's schema IDs.
        labels = []
        for lid, name in [(51, 'object_ready'), (52, 'object_actionable'), (53, 'object_infeasible'), (54, 'query')]:
            attrs = [(101, 'query_id'), (102, 'object_id'), (103, 'reason'), (104, 'hop-num'),
                     (105, 'category'), (106, 'query_text')]
            labels.append(dict(id=lid, name=name, attributes=[dict(id=i, name=n) for i,n in attrs]))
        self.save(self.root/'labels.json', {'results': labels})
        self.save(self.root/'data_meta/task_1.json', dict(frames=[dict(width=100,height=80)], size=31,
                                                       start_frame=0, stop_frame=30, deleted_frames=[]))
        self.annotation = dict(tags=[self.tag('q1', 20), self.tag('q2', 25)], shapes=[], tracks=[])
        from core.data_preparation.provenance import BATCHES
        provenance=self.root/'annotation_provenance';provenance.mkdir()
        record=provenance/'task_1.json'
        self.save(record,dict(schema_version=1,task_id=1,construction_group='legacy_human',dataset_source='synthetic',
            batches=[dict(name=name,priority=i,anchors=[],trajectories=[]) for i,name in enumerate(BATCHES)],human_full_tracks=[]))
        self.save(provenance/'manifest.json',dict(schema_version=1,kind='raw_annotation_provenance',status='COMPLETE',
            batch_inventory=[dict(name=name,priority=i) for i,name in enumerate(BATCHES)],
            tasks=[dict(task_id=1,path=record.name,sha256=hashlib.sha256(record.read_bytes()).hexdigest())]))

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def save(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    @staticmethod
    def attrs(**values):
        ids = dict(qid=101, oid=102, reason=103, hop=104, subtype=105, text=106)
        return [dict(spec_id=ids[k],value=v) for k,v in values.items()]

    def tag(self, qid, frame):
        return dict(id='tag-'+qid, label_id=54, frame=frame,
                    attributes=self.attrs(qid=qid,text='Original intention '+qid))

    def shape(self, sid, frame, box=(1,2,21,22), **updates):
        return dict(id=sid, frame=frame, type='rectangle', points=list(box),
                    outside=False, occluded=False, **updates)

    def run_builder(self):
        self.save(self.root/'annotations/task_1.json', self.annotation)
        return build_candidates(self.root, self.tasks)

    def test_dynamic_schema_mutable_identity_and_train_isolation(self):
        self.annotation['tracks'] = [dict(id=10,label_id=51, attributes=self.attrs(qid='q1',oid='o1'), shapes=[
            self.shape('s1',10), self.shape('s2',15, attributes=self.attrs(qid='q2',oid='o2'))])]
        result = self.run_builder()
        self.assertEqual([(r['query_id'],r['object_id']) for r in result['ready']], [('q1','o1'),('q2','o2')])
        self.assertEqual(len(result['ready']),2)
        self.assertTrue(all(r['object_name'] is None and r['split']=='train' for r in result['ready']))
        self.assertTrue(all(r['scene']=='Kitchen' and r['scene_bucket']=='kitchen' for r in result['ready']))
        self.assertFalse(any('task_2' in p or 'task_3' in p for p in result['input_hashes']))
        self.assertFalse(any((self.root/'annotations'/f'task_{i}.json').exists() for i in (2,3)))

    def test_future_outside_deleted_invalid_and_unclipped_boxes(self):
        self.annotation['tracks'] = [dict(id=10,label_id=52,attributes=self.attrs(qid='q1',oid='o1',reason='needs washing',hop='1 hop'), shapes=[
            self.shape('good',10), self.shape('future',21,box=(0,0,99,79)),
            dict(self.shape('outside',11),outside=True), self.shape('deleted',12),
            self.shape('bad-area',13,box=(10,2,10,22)), self.shape('bad-bounds',14,box=(-1,2,21,22)),
            dict(self.shape('polygon',15),type='polygon')])]
        meta=self.root/'data_meta/task_1.json';value=json.loads(meta.read_text());value['deleted_frames']=[12];self.save(meta,value)
        result=self.run_builder();row=result['donors'][0]
        self.assertEqual(row['frame_index'],10);self.assertEqual(row['source_reason'],'needs washing')
        self.assertEqual(row['source_hop_num'],'1 hop')
        self.assertEqual(row['provenance']['selection_method'],'reused_original_track_canonical')
        self.assertFalse(row['provenance']['query_frame_cutoff'])
        self.assertEqual(row['track_ids'],['10'])

    def test_largest_area_latest_tie_multitrack_and_no_gap_episode_inference(self):
        self.annotation['tracks'] = [dict(id=20,label_id=51,attributes=self.attrs(qid='q1',oid='o1'),shapes=[
            dict(self.shape('early-largest',0,box=(0,0,80,60)),occluded=True),
            dict(self.shape('gap',1),outside=True),self.shape('late-small',19)]),
            dict(id=21,label_id=51,attributes=self.attrs(qid='q1',oid='o1'),shapes=[self.shape('equal-area-later',5,box=(0,0,80,60))])]
        row=self.run_builder()['ready'][0]
        self.assertEqual(row['frame_index'],5);self.assertEqual(row['track_ids'],['20','21'])
        self.annotation['tracks'].pop()
        row=self.run_builder()['ready'][0]
        self.assertEqual(row['frame_index'],0);self.assertTrue(row['occluded'])

    def test_standalone_group_attributes_and_selected_reason(self):
        self.annotation['shapes'] = [dict(self.shape('a',9),label_id=53,
            attributes=self.attrs(qid='q1',oid='o1',reason='occupied now',subtype='hard-occupied')),
            dict(self.shape('b',18,box=(2,3,42,43)),label_id=53,
                 attributes=self.attrs(qid='q1',oid='o1',reason='occupied by another user',subtype='hard-occupied'))]
        row=self.run_builder()['donors'][0]
        self.assertEqual(row['frame_index'],18);self.assertEqual(row['source_infeasible_category'],'hard-occupied')
        self.assertEqual(row['source_reason'],'occupied by another user')
        self.assertEqual(row['bbox_norm1000'],[20.0,37.5,420.0,537.5])
        self.assertEqual(row['image_path'],'media/frames/task_1/frame_00000018.png')
        self.assertEqual(len(row['track_ids']),1)

    def test_permutation_determinism_without_cached_nouns(self):
        self.annotation['tracks'] = [dict(id=i,label_id=51,attributes=self.attrs(qid='q1',oid='o1'),
                                         shapes=[self.shape('s'+str(i),10)]) for i in (30,20)]
        one=self.run_builder();self.annotation['tracks'].reverse();two=self.run_builder()
        before,after=copy.deepcopy(one['ready']),copy.deepcopy(two['ready'])
        for rows in (before,after):
            for row in rows:row['provenance'].pop('annotation_sha256')
        self.assertEqual(before,after)
        self.assertEqual(one['ready'][0]['provenance']['selected_track_id'],'20')
        self.assertNotEqual(one['input_hashes']['annotations/task_1.json'],two['input_hashes']['annotations/task_1.json'])

    def test_conflicting_query_and_path_escape_fail_closed(self):
        self.annotation['tags'].append(self.tag('q1',19))
        self.annotation['tracks']=[dict(id=10,label_id=51,attributes=self.attrs(qid='q1',oid='o1'),shapes=[self.shape('s1',1)])]
        result=self.run_builder()
        self.assertEqual(result['ready'],[])
        self.assertIn('ambiguous_query_tag',{r['reason']for r in result['excluded']})
        tasks=json.loads(self.tasks.read_text());tasks['results'][0]['annotation_path']='../foreign.json';self.save(self.tasks,tasks)
        with self.assertRaisesRegex(ValueError,'stay inside'):
            self.run_builder()

    def test_mutable_identity_uses_original_exact_shape_attribute_merge(self):
        self.annotation['tracks']=[dict(id=10,label_id=52,
            attributes=self.attrs(qid='q1',oid='o1',reason='old query explanation',hop='2 hops'),shapes=[
                self.shape('q1-shape',1),
                self.shape('q2-shape',2,attributes=self.attrs(qid='q2',oid='o2'))])]
        rows={r['query_id']:r for r in self.run_builder()['donors']}
        self.assertEqual(rows['q1']['source_reason'],'old query explanation')
        self.assertEqual(rows['q2']['source_reason'],'old query explanation')
        self.assertEqual(rows['q2']['source_hop_num'],'2 hops')
        self.assertEqual(rows['q2']['source_attribute_frame'],2)
        self.assertEqual(rows['q2']['track_ids'],['10:identity_2'])

    def test_missing_or_inconsistent_scene_source_fails(self):
        (self.root/'queries.csv').unlink()
        with self.assertRaises(FileNotFoundError):self.run_builder()
        with (self.root/'queries.csv').open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['task_id','query_id','scene','split'])
            writer.writerows([[1,'q1','Kitchen','train'],[1,'q2','Home','train']])
        with self.assertRaisesRegex(ValueError,'conflicting scene'):self.run_builder()


if __name__ == '__main__':
    unittest.main()
