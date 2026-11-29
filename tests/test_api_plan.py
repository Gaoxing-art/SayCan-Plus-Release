"""Separate baseline requests use rebuilt positive rows and no GT."""
import json
import unittest
from tests.test_contracts import synthetic_row
from core.inference.dual_adapter import worker_input
from tools.run_api_baseline import request_plan


class APIPlanContract(unittest.TestCase):
    def test_dynamic_query_plan_has_all_states_without_GT(self):
        rows=[worker_input(synthetic_row('READY',1)),worker_input(synthetic_row('ACTIONABLE',2))]
        plan=request_plan(rows)
        self.assertEqual(len(plan),6)
        self.assertEqual(sum(x['score_record_id'] is not None for x in plan),2)
        self.assertEqual({x['category'] for x in plan},{'READY','ACTIONABLE','INFEASIBLE'})
        self.assertTrue(all('gt_slot' not in json.dumps(x) and 'tracks' not in json.dumps(x) for x in plan))


if __name__=='__main__':unittest.main()
