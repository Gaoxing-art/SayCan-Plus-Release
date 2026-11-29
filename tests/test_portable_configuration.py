"""Reader API routes and partial-category evaluation keep explicit semantics."""
import copy
import json
from pathlib import Path
import unittest

from core.augmentation.protocol import validate_config
from tests.test_contracts import synthetic_row
from tools.evaluate_dual_adapter import evaluate

REPO = Path(__file__).resolve().parents[1]


class PortableConfiguration(unittest.TestCase):
    def config(self):
        return json.loads((REPO/'configs/augmentation/fresh.json').read_text())

    def test_default_models_are_paper_models_but_common_id_is_editable(self):
        cfg = self.config()
        self.assertEqual(cfg['common']['model'], 'gemini-4-argon')
        self.assertEqual({k:v['model'] for k,v in cfg['state_verifiers'].items()},
                         {'gemini':'gemini-4-argon','claude':'claude-opus-5-5','kimi':'kimi-k3'})
        cfg['common']['model'] = 'reader-deployment-id'
        validate_config(cfg)
        cfg['common']['model'] = ''
        with self.assertRaises(ValueError): validate_config(cfg)

    def test_same_deployment_alias_can_belong_to_separate_providers(self):
        cfg = self.config(); cfg['active_verifiers'] = ['claude','kimi']
        for name in cfg['active_verifiers']:
            cfg['state_verifiers'][name].update(model='vision', base_url_env=name.upper()+'_API_BASE')
        validate_config(cfg)
        cfg['state_verifiers']['kimi']['base_url_env'] = 'CLAUDE_API_BASE'
        with self.assertRaises(ValueError): validate_config(cfg)

    def test_single_category_is_scored_without_claiming_three_state_macro(self):
        row = synthetic_row()
        pred = dict(record_id=row['record_id'], first_output='{"frame_id":"F002"}',
                    raw_output='{"prediction":{"frame_id":"F002","bbox":[100,200,300,400]}}')
        result, records = evaluate([row], [pred])
        self.assertEqual(records[0]['formal_iou'], 1.)
        self.assertEqual(result['all']['Positive_Micro_mIoU'], 1.)
        self.assertEqual(result['Macro_mIoU_present_categories'], 1.)
        self.assertIsNone(result['Macro_mIoU'])
        self.assertEqual(result['missing_categories'], ['ACTIONABLE','INFEASIBLE'])
        self.assertEqual(result['per_category']['ACTIONABLE']['positive_slots'], 0)
        self.assertIsNone(result['per_category']['ACTIONABLE']['Positive_Micro_mIoU'])
        self.assertNotIn('NaN', json.dumps(result, allow_nan=False))

    def test_empty_or_incomplete_prediction_coverage_is_an_explicit_error(self):
        with self.assertRaises(ValueError): evaluate([], [])
        with self.assertRaises(ValueError): evaluate([synthetic_row()], [])
