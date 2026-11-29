"""Synthetic CPU contracts for the unchanged formal inference/scoring interfaces."""
import copy
import json
import unittest

from core.inference.dual_adapter import worker_input, messages, infer_one, official
from core.inference.frame_contract import parse_frame, frame_hit
from core.evaluation.scoring import score


def synthetic_row(category='READY', task=1, unreachable=False):
    """Multiple legal evidence frames/objects; no released materialized split."""
    frames=[dict(sample_id=f'F{i:03d}',original_frame_idx=frame,timestamp=frame/6,
                 path=f'/synthetic/new-study/task_{task}/frame_{frame:08d}.png',width=100,height=100)
            for i,frame in enumerate([10,50,90])]
    boxes=[dict(frame_idx=80,bbox=[10,20,30,40])] if unreachable else [
        dict(frame_idx=10,bbox=[10,20,30,40]),dict(frame_idx=90,bbox=[10,20,30,40])]
    tracks=[dict(track_id='first-object',gt_object_id='1',boxes=boxes)]
    if not unreachable:
        tracks.append(dict(track_id='alternative-object',gt_object_id='2',
                           boxes=[dict(frame_idx=90,bbox=[60,60,80,80])]))
    return dict(record_id=f'synthetic:{task}:{category}',task_id=task,query_id='query-1',
        target_category=category,
        query=dict(task_id=task,query_id='query-1',query_text='What can I use for this intention?',
                   query_timestamp=15.,actual_video_path='/private/source.mp4',canonical_frame_id='F000'),
        manifest=dict(frames=frames),gt_slot=dict(tracks=tracks,sampling_reachable=not unreachable),
        canonical_training_choice='must not reach a model',unreachable_single_frame=False)


class Contracts(unittest.TestCase):
    def setUp(self):
        self.row=synthetic_row()

    def test_worker_has_no_gt_private_path_or_canonical_choice(self):
        projected=worker_input(self.row)
        self.assertEqual(projected,worker_input(projected))
        self.assertEqual(set(projected),{'record_id','task_id','query_id','target_category','query','manifest'})
        self.assertEqual(set(projected['query']),{'task_id','query_id','query_text','query_timestamp'})
        self.assertNotIn('gt_slot',projected);self.assertNotIn('canonical_training_choice',projected)

    def test_selected_frame_is_supplied_original_identity_not_list_position(self):
        frames=self.row['manifest']['frames']
        selected=parse_frame('{"frame_id":"F002"}',frames)
        self.assertEqual(selected['original_frame_idx'],90)
        self.assertNotEqual(selected['original_frame_idx'],2)
        self.assertFalse(parse_frame('{"frame_id":"F999"}',frames)['valid'])

    def test_duplicate_or_extra_frame_keys_are_rejected(self):
        for raw in ['{"frame_id":"F000","frame_id":"F002"}',
                    '{"frame_id":"F000","bbox":[1,2,3,4]}']:
            self.assertFalse(parse_frame(raw,self.row['manifest']['frames'])['valid'])

    def test_gt_hit_accepts_both_valid_frames_without_collapsing_targets(self):
        frames=self.row['manifest']['frames']
        self.assertTrue(frame_hit(self.row,parse_frame('{"frame_id":"F000"}',frames)))
        self.assertFalse(frame_hit(self.row,parse_frame('{"frame_id":"F001"}',frames)))
        self.assertTrue(frame_hit(self.row,parse_frame('{"frame_id":"F002"}',frames)))

    def test_three_calls_use_the_same_selected_original_frame(self):
        row=worker_input(self.row);selected=row['manifest']['frames'][2];seen=[]
        def generate(phase,frames,noun):
            seen.append((phase,[f['sample_id'] for f in frames],noun))
            return {'frame':'{"frame_id":"F002"}','name':'cup',
                    'bbox':'{"prediction":{"bbox":[100,200,300,400]}}'}[phase]
        result=infer_one(row,generate)
        self.assertEqual([x[0] for x in seen],['frame','name','bbox'])
        self.assertEqual(seen[1][1],seen[2][1]);self.assertEqual(seen[1][1],[selected['sample_id']])
        self.assertEqual(seen[2][2],'cup')
        self.assertEqual(json.loads(result['raw_output'])['prediction']['frame_id'],'F002')

    def test_null_frame_stops_without_name_or_bbox_fallback(self):
        seen=[]
        def generate(*args):seen.append(args);return '{"frame_id":null}'
        result=infer_one(worker_input(self.row),generate)
        self.assertEqual(len(seen),1)
        self.assertEqual(json.loads(result['raw_output']),{'prediction':None})

    def test_none_object_stops_before_bbox(self):
        seen=[]
        def generate(phase,*args):
            seen.append(phase);return '{"frame_id":"F000"}' if phase=='frame' else 'NONE'
        result=infer_one(worker_input(self.row),generate)
        self.assertEqual(seen,['frame','name']);self.assertEqual(result['logical_calls'],2)

    def test_prompt_router_reuses_original_builder_without_recursive_monkeypatch(self):
        baseline=official();old=baseline.build_multimodal_messages
        baseline.build_multimodal_messages=lambda *a,**k:(_ for _ in ()).throw(AssertionError('Must use preserved builder'))
        try:
            msg=messages(worker_input(self.row),'frame',self.row['manifest']['frames'],
                         lambda frame:{'type':'image','image':frame['path']})
            self.assertEqual([m['role'] for m in msg],['system','user'])
            self.assertNotIn('gt_slot',json.dumps(msg))
        finally:
            baseline.build_multimodal_messages=old

    def test_formal_score_accepts_each_matching_object_on_valid_frame(self):
        for box in [[100,200,300,400],[600,600,800,800]]:
            raw=json.dumps(dict(prediction=dict(frame_id='F002',bbox=box)))
            self.assertAlmostEqual(score(self.row,raw,'sft2',official())['formal_iou'],1.)

    def test_unavailable_evidence_remains_a_positive_zero_in_aggregate_evaluation(self):
        # All three state categories are present, as required by the formal macro metric.
        from tools.evaluate_dual_adapter import evaluate
        rows=[synthetic_row('READY',1),synthetic_row('ACTIONABLE',2),
              synthetic_row('INFEASIBLE',3,unreachable=True)]
        predictions=[dict(record_id=row['record_id'],first_output='{"frame_id":"F002"}',
                          raw_output='{"prediction":{"frame_id":"F002","bbox":[100,200,300,400]}}')
                     for row in rows]
        result,per_record=evaluate(rows,predictions)
        self.assertEqual(len(per_record),3)
        self.assertEqual(result['all']['positive_slots'],3)
        self.assertEqual(per_record[-1]['formal_iou'],0)
        self.assertAlmostEqual(result['all']['Positive_Micro_mIoU'],2/3)
        self.assertAlmostEqual(result['frame_GT_hit_rate'],2/3)


if __name__=='__main__':unittest.main()
