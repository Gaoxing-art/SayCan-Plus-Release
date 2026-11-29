"""Repair-method invariants on synthetic rows; no old materialized pool or cache."""
import copy
import json
import unittest
from tests import test_contracts as contract_fixture


def rollout_row():
    bundle=contract_fixture.synthetic_row()
    content=[]
    for frame in bundle['manifest']['frames']:
        content.extend([dict(type='text',text=f"[{frame['sample_id']} | timestamp={frame['timestamp']:.6f}s]"),
                        dict(type='image',image=frame['path'])])
    content.append(dict(type='text',text=bundle['query']['query_text']))
    prompt=[dict(role='system',content='Select a supplied frame for READY.'),
            dict(role='user',content=content)]
    return dict(record_id=bundle['record_id'],prompt=json.dumps(prompt),
                images=[f['path'] for f in bundle['manifest']['frames']],answer=json.dumps(bundle))


class ReproductionContracts(unittest.TestCase):
    def test_delete_only_wrong_frame_without_renumbering_remaining_valid_fids(self):
        from core.grpo.native.protocol import branch, gt_ids
        row=rollout_row();before=copy.deepcopy(row)
        decision=branch(row,'F001')
        child=decision['child_row']
        self.assertTrue(decision['second_valid'])
        self.assertEqual(child['images'],[row['images'][0],row['images'][2]])
        self.assertEqual([f['sample_id'] for f in json.loads(child['answer'])['manifest']['frames']],['F000','F002'])
        self.assertEqual(gt_ids(json.loads(child['answer'])),['F000','F002'])
        self.assertEqual(json.loads(child['prompt'])[0],json.loads(row['prompt'])[0])
        self.assertEqual(row,before)

    def test_multiple_verified_repair_answers_are_learned_on_original_full_window(self):
        from core.grpo.native.common import canonical
        from core.grpo.native.correction_targets import window_targets
        row=rollout_row();before=copy.deepcopy(row)
        source=canonical(dict(prompt=row['prompt'],images=row['images']))
        attempts=[dict(root_index=i,first_frame_id='F001',second_valid=True,
                       second_frame_id=target,second_reward=1)
                  for i,target in enumerate(['F000','F002'])]
        targets,events=window_targets(row,attempts,source)
        self.assertEqual({t['frame_id'] for t in targets},{'F000','F002'})
        self.assertAlmostEqual(sum(t['weight'] for t in targets),1.)
        self.assertTrue(all(t['row']==before and len(t['row']['images'])==3 for t in targets))
        self.assertTrue(all(e['status']=='VERIFIED_RETURN' for e in events))
        attempts.append(copy.deepcopy(attempts[0]))
        deduplicated,_=window_targets(row,attempts,source)
        self.assertEqual(len(deduplicated),2)
        self.assertEqual(row,before)

    def test_invalid_or_first_correct_answers_cannot_create_false_repair_targets(self):
        from core.grpo.native.common import canonical
        from core.grpo.native.correction_targets import window_targets
        row=rollout_row();source=canonical(dict(prompt=row['prompt'],images=row['images']))
        attempts=[dict(root_index=0,first_frame_id='F999',second_valid=True,second_frame_id='F000',second_reward=1),
                  dict(root_index=1,first_frame_id='F000',second_valid=True,second_frame_id='F002',second_reward=1)]
        targets,events=window_targets(row,attempts,source)
        self.assertEqual(targets,[])
        self.assertEqual([e['status'] for e in events],['NO_ELIGIBLE_CHILD','CORRECT_FIRST_NO_RETURN'])
        false_hit=[dict(root_index=0,first_frame_id='F001',second_valid=True,second_frame_id='F001',second_reward=1)]
        with self.assertRaises(AssertionError):window_targets(row,false_hit,source)
        with self.assertRaises(AssertionError):window_targets(row,attempts,'changed-original-view')

    def test_answer_only_repair_loss_keeps_all_eight_source_windows_in_denominator(self):
        import torch
        from core.grpo.native.correction_losses import correction_loss
        logp=torch.tensor([[-2.,-4.,-100.],[-6.,-20.,-30.]],requires_grad=True,device='cpu')
        mask=torch.tensor([[1,1,0],[1,0,0]],device='cpu')
        weights=torch.tensor([.5,.5],device='cpu')
        loss,nll=correction_loss(logp,mask,weights,world_size=1,eta=.02)
        self.assertTrue(torch.equal(nll,torch.tensor([3.,6.])))
        self.assertAlmostEqual(loss.item(),.02*(3*.5+6*.5)/8,places=7)
        loss.backward()
        self.assertEqual(logp.grad[0,2].item(),0)
        self.assertEqual(logp.grad[1,1].item(),0)
        scaled,_=correction_loss(logp.detach(),mask,weights,world_size=2,eta=.02)
        self.assertAlmostEqual(scaled.item(),loss.item()*2,places=7)


if __name__=='__main__':unittest.main()
