"""CPU-only manual State-Verify contracts; templates are never acceptances."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.augmentation import pipeline, prompts, protocol
from core.augmentation.human import HumanReviewRequired, load_decisions, prepare_queue


class FreshHuman(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name) / 'new-study';self.output.mkdir()
        self.manifest = dict(protocol_hash='new-study-protocol', prompts=prompts.PROMPTS,
                             config=dict(decoding=dict(temperature=0,max_tokens=4096),active_verifiers=['human']))
        self.jobs = []
        for number in range(2):
            images = []
            for kind in ['ready','donor','foreground']:
                path=self.output/'originals'/(str(number)+'-'+kind+'.png');path.parent.mkdir(exist_ok=True)
                Image.new('RGB',(8,8),(number*30,50,90)).save(path);images.append(str(path))
            self.jobs.append(dict(case_id='new-case-'+str(number), category='ACTIONABLE',
                ready=dict(query_text='What can I drink from?',scene_bucket='kitchen',image_path=images[0],image_sha256=protocol.sha(images[0])),
                donor=dict(id='donor-'+str(number),query_text='Serve a drink',object_name='cup',source_reason='Needs washing',
                           image_path=images[1],image_sha256=protocol.sha(images[1]),
                           reason_filter=dict(visible_state_evidence='visible dirt')),
                donor_asset=dict(foreground_path=images[2],files_sha256={images[2]:protocol.sha(images[2])}),
                required_context=['visible support']))
        self.prefix=dict(protocol_hash=self.manifest['protocol_hash'],jobs=self.jobs,exclusions=[])
        pipeline.save_stage(self.output,'common_prefix',self.prefix)

    def tearDown(self): self.temp.cleanup()

    def write_reviews(self, decisions=('PASS','REJECT')):
        prepare_queue(self.output,self.manifest,self.prefix)
        value=protocol.read(self.output/'human/response_template.json')
        for row, decision in zip(value['reviews'],decisions):
            row.update(reviewed=True,decision=decision,reviewer_id='researcher-01',
                       explanation='Inspected all supplied original images and target intention')
        protocol.atomic(self.output/'human/reviews.json',value)
        return value

    def test_queue_matches_model_payload_images_prompt_and_fingerprint_exactly(self):
        queue=prepare_queue(self.output,self.manifest,self.prefix)
        self.assertEqual(queue['system_prompt'],self.manifest['prompts']['state_verify'])
        self.assertEqual(queue['model_decoding_parameters'],self.manifest['config']['decoding'])
        self.assertIs(queue['human_uses_model_decoding'],False)
        for job, case in zip(self.jobs,queue['cases']):
            payload,images=pipeline.state_inputs(job)
            self.assertEqual(case['payload'],payload)
            self.assertEqual(case['user_text'],protocol.canonical(payload))
            self.assertEqual([x['path'] for x in case['images']],images)
            self.assertEqual([x['sha256'] for x in case['images']],[protocol.sha(p) for p in images])
            fingerprint=protocol.identity(dict(prompt=self.manifest['prompts']['state_verify'],payload=payload,
                                               images_sha256=[protocol.sha(p) for p in images],decoding=self.manifest['config']['decoding']))
            self.assertEqual(case['input_sha256'],fingerprint)

    def test_template_is_null_and_missing_reviews_never_default_to_pass(self):
        prepare_queue(self.output,self.manifest,self.prefix)
        value=protocol.read(self.output/'human/response_template.json')
        self.assertTrue(all(x['decision'] is None and x['reviewed'] is False for x in value['reviews']))
        self.assertFalse((self.output/'human/reviews.json').exists())
        with self.assertRaises(HumanReviewRequired): load_decisions(self.output,self.manifest,self.prefix)
        self.assertFalse((self.output/'human/decisions.receipt.json').exists())

    def test_explicit_pass_reject_uncertain_are_preserved_and_receipted(self):
        self.write_reviews(('PASS','UNCERTAIN'))
        result=load_decisions(self.output,self.manifest,self.prefix)
        self.assertEqual([x['decision'] for x in result.values()],['PASS','UNCERTAIN'])
        self.assertTrue(all(x['reviewer_id']=='researcher-01' and x['reviewed'] is True for x in result.values()))
        receipt=protocol.read(self.output/'human/decisions.receipt.json')
        self.assertEqual(receipt['reviews_file_sha256'],protocol.sha(self.output/'human/reviews.json'))
        self.assertEqual(receipt['decisions_sha256'],protocol.identity(result))
        self.assertEqual(load_decisions(self.output,self.manifest,self.prefix),result)

    def test_partial_null_and_unconfirmed_reviews_remain_pending(self):
        original=self.write_reviews()
        variants=[]
        partial=copy.deepcopy(original);partial['reviews'].pop();variants.append(partial)
        for key,value in [('decision',None),('reviewed',False),('reviewed',1),('reviewer_id',' '),('explanation','')]:
            candidate=copy.deepcopy(original);candidate['reviews'][0][key]=value;variants.append(candidate)
        for candidate in variants:
            with self.subTest(candidate=candidate['reviews']):
                protocol.atomic(self.output/'human/reviews.json',candidate)
                with self.assertRaises(HumanReviewRequired): load_decisions(self.output,self.manifest,self.prefix)
        self.assertFalse((self.output/'human/decisions.receipt.json').exists())

    def test_extra_duplicate_historical_wrong_protocol_or_wrong_input_is_rejected(self):
        original=self.write_reviews();variants=[]
        duplicate=copy.deepcopy(original);duplicate['reviews'].append(copy.deepcopy(duplicate['reviews'][0]));variants.append(duplicate)
        for key,value in [('case_id','historical-case'),('protocol_hash','old-protocol'),
                          ('input_sha256','old-fingerprint'),('decision','PASS '),('unexpected',True)]:
            candidate=copy.deepcopy(original);candidate['reviews'][0][key]=value;variants.append(candidate)
        other=copy.deepcopy(original);other['queue_sha256']='other-queue';variants.append(other)
        for candidate in variants:
            with self.subTest(candidate=candidate):
                protocol.atomic(self.output/'human/reviews.json',candidate)
                with self.assertRaises(ValueError): load_decisions(self.output,self.manifest,self.prefix)
        self.assertFalse((self.output/'human/decisions.receipt.json').exists())

    def test_preparation_never_overwrites_user_reviews(self):
        value=self.write_reviews();path=self.output/'human/reviews.json';before=path.read_bytes()
        prepare_queue(self.output,self.manifest,self.prefix)
        self.assertEqual(path.read_bytes(),before)

    def test_imported_document_changes_cannot_silently_overwrite_receipt(self):
        value=self.write_reviews();load_decisions(self.output,self.manifest,self.prefix)
        receipt=self.output/'human/decisions.receipt.json';before=receipt.read_bytes()
        value['reviews'][0]['decision']='REJECT';protocol.atomic(self.output/'human/reviews.json',value)
        with self.assertRaises(ValueError): load_decisions(self.output,self.manifest,self.prefix)
        self.assertEqual(receipt.read_bytes(),before)

    def test_changed_image_or_queue_is_rejected(self):
        self.write_reviews()
        file=Path(self.jobs[0]['donor_asset']['foreground_path']);Image.new('RGB',(8,8),'red').save(file)
        with self.assertRaises(ValueError): load_decisions(self.output,self.manifest,self.prefix)

    def test_no_posthoc_human_import_after_model_or_complete_stage(self):
        self.write_reviews()
        protocol.atomic(self.output/'state_verification.json',{'already_ran_models':True})
        with self.assertRaises(ValueError): load_decisions(self.output,self.manifest,self.prefix)

    def test_completed_run_can_read_same_frozen_human_decisions(self):
        self.write_reviews();expected=load_decisions(self.output,self.manifest,self.prefix)
        protocol.atomic(self.output/'COMPLETE.json',{'completed_after_review':True})
        self.assertEqual(load_decisions(self.output,self.manifest,self.prefix),expected)

    def test_external_or_symlinked_reviews_are_not_imported(self):
        prepare_queue(self.output,self.manifest,self.prefix)
        outside=Path(self.temp.name)/'old-reviews.json';outside.write_text('{}')
        (self.output/'human/reviews.json').symlink_to(outside)
        with self.assertRaises(ValueError): load_decisions(self.output,self.manifest,self.prefix)

    def test_duplicate_json_keys_are_not_accepted(self):
        self.write_reviews();path=self.output/'human/reviews.json'
        path.write_text('{"protocol_hash":"x","protocol_hash":"y"}')
        with self.assertRaises(ValueError): load_decisions(self.output,self.manifest,self.prefix)

    def test_human_preparation_and_import_make_no_paid_or_gpu_calls(self):
        with patch('core.augmentation.reviewer._http',side_effect=AssertionError('No network')):
            with patch('subprocess.run',side_effect=AssertionError('No model process')):
                self.write_reviews();result=load_decisions(self.output,self.manifest,self.prefix)
        self.assertEqual(len(result),2)

    def test_unselected_human_cannot_create_queue_or_import_old_reviews(self):
        self.manifest['config']['active_verifiers']=['gemini']
        with self.assertRaisesRegex(ValueError,'not selected'):
            prepare_queue(self.output,self.manifest,self.prefix)
        with self.assertRaisesRegex(ValueError,'not selected'):
            load_decisions(self.output,self.manifest,self.prefix)
        self.assertFalse((self.output/'human').exists())


if __name__ == '__main__': unittest.main()
