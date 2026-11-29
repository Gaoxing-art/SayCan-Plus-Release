"""Selectable model-only runs; all models/workers are synthetic CPU fixtures."""
import copy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from tests import test_fresh_pipeline as fixtures
from core.augmentation import pipeline, prompts, protocol
from core.augmentation.human import HumanReviewRequired


class ModelOnly(unittest.TestCase):
    def setUp(self):
        self.study=fixtures.FreshPipeline('test_default_run_without_execute_is_plan_only')
        self.study.setUp();self.addCleanup(self.study.tearDown)
        self.study.config['active_verifiers']=['gemini']

    def test_human_paper_default_allows_an_explicit_automatic_gemini_run(self):
        default=protocol.read(protocol.REPO/'configs/augmentation/fresh.json')
        self.assertEqual(default['active_verifiers'],['human'])
        self.study.fixture();reviewer=fixtures.FakeReviewer(states={'gemini':'PASS'})
        backend=fixtures.FakeBackend(self.study.output)
        result=pipeline.run(self.study.output,execute=True,stage='all',namer=self.study.namer,
                            reviewer=reviewer,backend=backend)
        self.assertEqual(result['accepted'],{'gemini':1})
        self.assertEqual(result['active_verifiers'],['gemini'])
        self.assertEqual([x['endpoint'] for x in reviewer.calls if x['phase']=='state_verify'],['gemini'])
        self.assertEqual(len(backend.rendered),1)
        self.assertFalse((self.study.output/'human').exists())
        self.assertEqual({p.name for p in (self.study.output/'accepted').iterdir()},{'gemini.json'})
        for name in ['common_prefix','state_verification','COMPLETE']:
            self.assertEqual(protocol.read(self.study.output/(name+'.json'))['active_verifiers'],['gemini'])

    def test_independent_claude_or_kimi_requires_no_human_and_calls_only_selected_state(self):
        for arm in ['claude','kimi']:
            with self.subTest(arm=arm):
                # Separate immutable run directories for independent model choices.
                if arm=='kimi':
                    self.study.output=Path(self.study.temp.name)/'second-model-study';self.study.output.mkdir()
                    self.study.namer=fixtures.FakeNamer()
                self.study.config['active_verifiers']=[arm]
                self.study.fixture();reviewer=fixtures.FakeReviewer(states={arm:'PASS'})
                result,reviewer,backend=self.study.run_fake(reviewer)
                self.assertEqual(result['accepted'],{arm:1})
                self.assertEqual([x['endpoint'] for x in reviewer.calls if x['phase']=='state_verify'],[arm])
                self.assertFalse((self.study.output/'human').exists())
                self.assertEqual(len(backend.rendered),1)

    def test_multiple_models_share_prefix_and_pixels_without_creating_human(self):
        self.study.config['active_verifiers']=['gemini','claude']
        self.study.fixture()
        result,reviewer,backend=self.study.run_fake(fixtures.FakeReviewer(states={'gemini':'PASS','claude':'PASS'}))
        self.assertEqual(result['accepted'],{'gemini':1,'claude':1})
        calls=[x for x in reviewer.calls if x['phase']=='state_verify']
        self.assertEqual([x['endpoint'] for x in calls],['gemini','claude'])
        self.assertEqual(calls[0]['payload'],calls[1]['payload'])
        self.assertEqual(calls[0]['image_bytes'],calls[1]['image_bytes'])
        self.assertEqual(len(backend.rendered),1)
        rows=[protocol.read(self.study.output/'accepted'/(arm+'.json'))[0] for arm in ['gemini','claude']]
        self.assertEqual(rows[0]['final_image_sha256'],rows[1]['final_image_sha256'])
        self.assertFalse((self.study.output/'human').exists())

    def test_real_reviewer_preflight_and_dispatch_do_not_require_unselected_credentials(self):
        for arm in ['claude','kimi']:
            endpoint=self.study.config['state_verifiers'][arm]
            endpoint.update(base_url_env='UNSET_'+arm.upper()+'_BASE',api_key_env='UNSET_'+arm.upper()+'_KEY')
        self.study.fixture();backend=fixtures.FakeBackend(self.study.output)
        oracle=fixtures.FakeReviewer(states={'gemini':'PASS'});transport_calls=[]
        def fake_http(url,headers,body):
            transport_calls.append(copy.deepcopy(body))
            system=body['messages'][0]['content']
            phase=next(phase for phase,prompt in prompts.PROMPTS.items() if prompt==system)
            payload=json.loads(body['messages'][1]['content'][0]['text'])
            value=oracle.review(phase,payload,[],endpoint='gemini' if phase=='state_verify' else None,
                                validator=lambda x:prompts.validate(phase,x,required_context=payload.get('required_context',()),
                                    expected_category=payload.get('expected_category')))
            return dict(model=body['model'],choices=[dict(finish_reason='stop',message=dict(content=json.dumps(value)))])
        with patch.dict(os.environ,{'SAYCAN_API_BASE':'https://no-network.invalid/v1','SAYCAN_API_KEY':'synthetic-test-secret'},clear=True), \
             patch('core.augmentation.reviewer._http',side_effect=fake_http):
            result=pipeline.run(self.study.output,execute=True,stage='all',backend=backend,namer=self.study.namer)
        self.assertEqual(result['accepted'],{'gemini':1})
        self.assertTrue(transport_calls)
        self.assertEqual({body['model'] for body in transport_calls},{'gemini-4-argon'})
        self.assertFalse((self.study.output/'human').exists())

    def test_human_only_and_human_plus_model_are_explicit_optional_routes(self):
        self.study.config['active_verifiers']=['human']
        self.study.config['state_verifiers']={}
        self.study.fixture();result,reviewer,backend=self.study.run_fake()
        self.assertEqual(result['accepted'],{'human':1})
        self.assertFalse(any(x['phase']=='state_verify' for x in reviewer.calls))
        self.assertEqual(len(backend.rendered),1)

    def test_explicit_human_is_never_automatically_passed(self):
        self.study.config['active_verifiers']=['human','gemini'];self.study.fixture()
        reviewer=fixtures.FakeReviewer();backend=fixtures.FakeBackend(self.study.output)
        with self.assertRaises(HumanReviewRequired):
            pipeline.run(self.study.output,execute=True,stage='all',namer=self.study.namer,
                         reviewer=reviewer,backend=backend)
        self.assertFalse(any(x['phase']=='state_verify' for x in reviewer.calls))
        self.assertFalse((self.study.output/'human/reviews.json').exists())
        self.assertTrue(all(x['decision'] is None and x['reviewed'] is False for x in
                            protocol.read(self.study.output/'human/response_template.json')['reviews']))

    def test_unselected_old_human_file_is_not_imported_as_a_decision(self):
        self.study.fixture();folder=self.study.output/'human';folder.mkdir()
        (folder/'reviews.json').write_text('old unrelated malformed human data')
        result,_,_=self.study.run_fake(fixtures.FakeReviewer(states={'gemini':'PASS'}))
        self.assertEqual(result['accepted'],{'gemini':1})
        self.assertFalse((folder/'queue.json').exists())
        self.assertFalse((folder/'decisions.receipt.json').exists())

    def test_resume_cannot_add_model_or_human_without_new_prepare(self):
        self.study.fixture();_,reviewer,backend=self.study.run_fake(fixtures.FakeReviewer(states={'gemini':'PASS'}))
        path=self.study.output/'manifest.json';manifest=protocol.read(path)
        manifest['config']['active_verifiers']=['gemini','human'];protocol.atomic(path,manifest)
        before=(len(reviewer.calls),len(backend.events),len(self.study.namer.worker_specs))
        with self.assertRaisesRegex(ValueError,'Manifest integrity'):
            pipeline.run(self.study.output,execute=True,reviewer=reviewer,backend=backend,namer=self.study.namer)
        self.assertEqual((len(reviewer.calls),len(backend.events),len(self.study.namer.worker_specs)),before)


if __name__=='__main__': unittest.main()
