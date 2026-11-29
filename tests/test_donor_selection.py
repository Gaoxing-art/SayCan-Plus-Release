"""Original eight-to-two donor science with fresh CPU fixtures, no model/API."""
import copy
from pathlib import Path
import unittest

from core.augmentation import donor_selection as selection,prompts,protocol
from tests import test_fresh_pipeline as fixture


class DonorSelection(unittest.TestCase):
    def simple(self):
        ready=[dict(id='r',task_id=1,object_id='1',object_name='cup',scene_bucket='kitchen')]
        donors=[dict(id=f'd{i:02d}',task_id=1,object_id='1',object_name='cup',scene_bucket='kitchen',category='ACTIONABLE') for i in range(12)]
        reasons={d['id']:dict(decision='KEEP') for d in donors}
        return ready,donors,reasons

    def test_explicit_scene_mapping_and_unknown_fail(self):
        self.assertEqual(selection.scene_bucket(' Kitchen '),'kitchen')
        self.assertEqual(selection.scene_bucket('厨房'),'kitchen')
        self.assertEqual(selection.scene_bucket('factory_or_workshop'),'non_kitchen')
        self.assertEqual(selection.scene_bucket('商店或仓库'),'non_kitchen')
        with self.assertRaisesRegex(ValueError,'Unresolved scene'):
            selection.scene_bucket('a newly invented scene')

    def test_draw_is_eight_per_state_same_name_and_scene_without_added_identity_rule(self):
        ready,donors,reasons=self.simple()
        donors.extend([dict(donors[0],id='other-name',object_name='plate'),dict(donors[0],id='other-scene',scene_bucket='non_kitchen')])
        reasons.update({'other-name':dict(decision='KEEP'),'other-scene':dict(decision='KEEP')})
        groups=selection.sample_groups(ready,donors,reasons,17)
        self.assertEqual(len(groups),2)
        self.assertEqual(len(groups[0]['sampled_ids']),8)
        self.assertEqual(groups[1]['sampled_ids'],[])
        self.assertNotIn('other-name',groups[0]['ordinary_pool_ids'])
        self.assertNotIn('other-scene',groups[0]['ordinary_pool_ids'])
        self.assertEqual(len(groups[0]['ordinary_pool_ids']),12)  # IDs are query scoped, no new same-video ban.
        self.assertEqual(groups,selection.sample_groups(ready,list(reversed(donors)),reasons,17))

    def test_best2_rejects_invented_duplicate_or_wrong_count_ids(self):
        for ids in [['a','x'],['a','a'],['a'],['a','b','c']]:
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                prompts.validate('select_best',dict(selected_ids=ids,selection_reason='explicit mock'),allowed_ids=['a','b','c'])
        self.assertEqual(prompts.validate('select_best',dict(selected_ids=['c','a'],selection_reason='best-first'),allowed_ids=['a','b','c'])['selected_ids'],['c','a'])

    def test_source_evidence_boundaries_reject_destination_leaks(self):
        with self.assertRaises(ValueError):
            prompts.validate_request('reason_filter',dict(object_name='cup',source_state='ACTIONABLE',source_reason='dirty',
                source_hop_num='',source_infeasible_category='',target_query='new purpose'),[])
        with self.assertRaises(ValueError):
            prompts.validate_request('state_verify',dict(candidate_id='x',object_name='cup',expected_category='ACTIONABLE',
                scene_bucket='kitchen',target_query='drink',source_reason_state_hint='dirty'),['ready.png','fg.png'])

    def integration(self):
        f=fixture.FreshPipeline(methodName='runTest');f.setUp();self.addCleanup(f.tearDown)
        ids=tuple(f'donor{i:02d}' for i in range(12));f.fixture(ids)
        return f,ids

    def test_sample_union_only_then_best2_and_every_selected_verifier_sees_every_case(self):
        f,ids=self.integration()
        result,reviewer,backend=f.run_fake()
        sample=protocol.read(f.output/'donor_samples.json')['groups'][0]['sampled_ids']
        self.assertEqual(len(sample),8)
        self.assertEqual(set(backend.events[0][1]),set(sample))
        best=[c for c in reviewer.calls if c['phase']=='select_best']
        self.assertEqual(len(best),1)
        self.assertEqual([x['candidate_id'] for x in best[0]['payload']['candidates']],sorted(sample))
        self.assertNotIn('target_query',best[0]['payload'])
        jobs=protocol.read(f.output/'common_prefix.json')['jobs']
        self.assertEqual(len(jobs),2)
        self.assertEqual(result['accepted'],{arm:2 for arm in protocol.ARMS})
        state=[c for c in reviewer.calls if c['phase']=='state_verify']
        self.assertEqual(len(state),2*len(protocol.MODEL_ARMS))
        for i in [0,3]:
            self.assertTrue(all(c['payload']==state[i]['payload'] and c['image_bytes']==state[i]['image_bytes'] for c in state[i:i+3]))
            self.assertEqual(len(state[i]['image_bytes']),1)
        self.assertEqual(len(backend.rendered),2)  # Both best2 donors get independent generation, not primary+backup.

    def test_gate1_failures_do_not_refill_and_one_remaining_needs_no_ranking(self):
        f,ids=self.integration()
        reviewer=fixture.FakeReviewer(foreground_fail=ids[:-1])
        _,reviewer,backend=f.run_fake(reviewer)
        sample=protocol.read(f.output/'donor_samples.json')['groups'][0]['sampled_ids']
        self.assertEqual(len(sample),8)
        self.assertEqual(set(backend.events[0][1]),set(sample))
        selected=protocol.read(f.output/'donor_selection.json')['groups'][0]
        self.assertLessEqual(len(selected['selected_ids']),1)
        self.assertFalse(any(c['phase']=='select_best' for c in reviewer.calls))
        self.assertTrue(set(selected['selected_ids'])<=set(sample))

    def test_intermediate_stage_seal_tampering_fails_before_new_calls(self):
        f,ids=self.integration()
        _,reviewer,backend=f.run_fake()
        before=(len(reviewer.calls),len(backend.events))
        path=f.output/'donor_selection.json';value=protocol.read(path)
        value['groups'][0]['selected_ids']=[];protocol.atomic(path,value)
        with self.assertRaises(ValueError):f.run_fake(reviewer,backend)
        self.assertEqual((len(reviewer.calls),len(backend.events)),before)


if __name__=='__main__':unittest.main()
