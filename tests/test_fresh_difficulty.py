"""Fresh SFT2/difficulty contracts; no model weights, GPU or external calls."""
import copy
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from core.data_preparation.benchmark import read, sha, materialize
from core.data_preparation.difficulty import (prepare_profile, verify_profile_job,
    execute_profile, finalize_profile, verify_selection, measurements, digest, write)
from tests import test_raw_benchmark_inputs as raw_fixtures


class FreshDifficulty(unittest.TestCase):
    def setUp(self):
        self.f = raw_fixtures.RawBenchmarkInputs(methodName='runTest')
        self.f.setUp()
        self.root = self.f.root
        annotation = {'tags': [self.f.tag(str(i),40+i) for i in range(1,4)],
            'tracks': [self.f.track(i,qid=str(i),shapes=[self.f.shape(i*10,0),self.f.shape(i*10+1,40+i)]) for i in range(1,4)], 'shapes':[]}
        self.f.write(self.f.raw/'annotations/task_1.json',annotation)
        self.build, _ = self.f.build(splits=['train'])
        videos = self.root/'external'
        (videos/'videos').mkdir(parents=True)
        (videos/'videos/1.mp4').write_bytes(b'synthetic-video')
        class FakeExtractor:
            def ensure_frames(self, request):
                for frame in request['frames']:
                    path=Path(frame['path']);path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(b'synthetic-png-'+str(frame['original_frame_idx']).encode())
            def close(self):
                pass
        self.videos,self.extractor_factory=videos,FakeExtractor
        materialize(self.build,videos_root=videos,extractor_factory=FakeExtractor)
        self.adapter,self.model=self.root/'new-sft2',self.root/'local-8b'
        self.adapter.mkdir();self.model.mkdir()
        self.f.write(self.model/'config.json',{'model_type':'qwen3_vl'})
        (self.adapter/'adapter_model.safetensors').write_bytes(b'explicit synthetic tensor fixture')
        self.f.write(self.adapter/'adapter_config.json',{'peft_type':'LORA'})
        self.f.write(self.adapter/'SAYCAN_STAGE.json',{'stage':'frame_sft2','completed':True,
            'native_assistant_CE':True,'step':7,'expected_updates':7,
            'adapter_sha256':sha(self.adapter/'adapter_model.safetensors'),
            'source_file':str(self.build/'frame_sft_train.json'),
            'source_sha256':sha(self.build/'frame_sft_train.json'),
            'base_model_config_sha256':sha(self.model/'config.json')})
        self.scenes=self.root/'scenes.csv'
        with self.scenes.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['task_id','query_id','scene','split'])
            writer.writeheader()
            writer.writerows([{'task_id':1,'query_id':str(i),'scene':'Kitchen','split':'train'} for i in range(1,4)])

    def tearDown(self):
        self.f.tearDown()

    def prepare(self,name='profile',**kw):
        return prepare_profile(self.build,self.adapter,self.model,self.root/name,scene_path=self.scenes,**kw)

    def fake_measure(self,jobfile, *, error=False, cap=False):
        job=read(jobfile)
        pool={r['record_id']:json.loads(r['answer']) for r in [json.loads(x) for x in (self.build/'grpo_train.jsonl').read_text().splitlines()]}
        observed=[]
        for q in read(job['query_inputs_path']):
            bundle=pool[q['record_id']]
            gt={b['frame_idx'] for t in bundle['gt_slot']['tracks'] for b in t['boxes']}
            right=next(f['sample_id'] for f in q['frames'] if f['original_frame_idx'] in gt)
            wrong=next(f['sample_id'] for f in q['frames'] if f['original_frame_idx'] not in gt)
            ids=([right,wrong,right,wrong,right] if q['query_id']=='1' else [right]*5 if q['query_id']=='2' else [wrong]*5)
            valid=[True]*5
            raw=['<think>synthetic reasoning</think>'+json.dumps({'frame_id':fid}) for fid in ids]
            if cap and q['query_id']=='1':
                valid[0]=False;ids[0]=None
            observed.append({'record_id':q['record_id'],'job_identity':job['job_identity'],
                'source_row_sha256':q['source_row_sha256'],'status':'error' if error else 'success',
                'raw_outputs':raw,'generation_valid':valid,'greedy_frame_id':ids[0],'sampled_frame_ids':ids[1:]})
        output=Path(job['output'])
        (output/'measurements.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in observed))
        write(output/'measurements_receipt.json',{'schema_version':1,'status':'COMPLETE','job_identity':job['job_identity'],
            'query_inputs_sha256':job['query_inputs_sha256'],'measurements_sha256':sha(output/'measurements.jsonl'),
            'frame_adapter_sha256':job['frame_adapter_sha256'],'unchanged_adapter':True,'training_updates':0})

    def test_prepare_is_train_only_new_sft2_and_gt_free(self):
        jobfile=self.prepare()
        job=verify_profile_job(jobfile)
        inputs=read(job['query_inputs_path'])
        self.assertEqual(job['records'],3)
        self.assertEqual(job['model_calls_planned'],15)
        self.assertEqual(job['generation']['sample_n'],4)
        self.assertEqual(job['generation']['batch_size'],4)
        self.assertEqual({r['task_id'] for r in inputs},{1})
        self.assertTrue(all('answer' not in q and 'GT_frame_ids' not in q and 'gt_slot' not in q for q in inputs))
        self.assertFalse((Path(job['output'])/'measurements.jsonl').exists())

    def test_real_finalize_reparses_raw_outputs_and_removes_measured_extremes(self):
        jobfile=self.prepare()
        self.fake_measure(jobfile)
        output=self.root/'selected'
        result=finalize_profile(jobfile,output)
        self.assertEqual(result['selected_queries'],1)
        self.assertEqual(result['selected_records'],1)
        self.assertEqual(result['observed_extreme_queries'],2)
        self.assertTrue(result['selected_record_ids'][0].startswith('T0001_Q1_'))
        self.assertEqual(verify_selection(output),result)
        source={(json.loads(line)['record_id']):line for line in (self.build/'grpo_train.jsonl').read_bytes().splitlines(keepends=True)}
        self.assertEqual((output/'train.jsonl').read_bytes(),source[result['selected_record_ids'][0]])

    def test_capped_valid_json_cannot_be_counted_as_hit(self):
        jobfile=self.prepare()
        self.fake_measure(jobfile,cap=True)
        _,rows=measurements(jobfile)
        self.assertIsNone(rows['T0001_Q1_READY'][0])
        self.assertEqual(finalize_profile(jobfile,self.root/'selected')['selected_queries'],1)

    def test_infrastructure_error_is_not_a_data_exclusion(self):
        jobfile=self.prepare()
        self.fake_measure(jobfile,error=True)
        with self.assertRaisesRegex(ValueError,'infrastructure-failed'):
            finalize_profile(jobfile,self.root/'selected')
        self.assertFalse((self.root/'selected').exists())

    def test_old_or_wrong_sft_receipt_cannot_be_profiled(self):
        stage=read(self.adapter/'SAYCAN_STAGE.json')
        stage['source_sha256']='0'*64
        self.f.write(self.adapter/'SAYCAN_STAGE.json',stage)
        with self.assertRaisesRegex(ValueError,'fresh Frame SFT2'):
            self.prepare()
        self.assertFalse((self.root/'profile').exists())

    def test_prepared_inputs_model_media_and_measurements_are_locked(self):
        jobfile=self.prepare()
        job=read(jobfile)
        image=Path(next(iter(job['media_sha256'])))
        image.write_bytes(b'drift')
        with self.assertRaisesRegex(ValueError,'input changed'):
            verify_profile_job(jobfile)

    def test_execute_calls_real_worker_contract_only_when_explicit(self):
        jobfile=self.prepare()
        with patch('core.data_preparation.difficulty.subprocess.run') as runner:
            runner.side_effect=lambda *a,**kw:self.fake_measure(jobfile)
            receipt=execute_profile(jobfile,python='synthetic-python',gpu='2')
        self.assertEqual(receipt['status'],'COMPLETE')
        argv=runner.call_args.args[0]
        self.assertIn('--job',argv)
        self.assertTrue(argv[1].endswith('profile_worker.py'))
        self.assertEqual(runner.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'2')
        self.assertEqual(runner.call_args.kwargs['env']['HF_HUB_OFFLINE'],'1')

    def test_selected_rows_and_receipt_cannot_be_silently_changed(self):
        jobfile=self.prepare()
        self.fake_measure(jobfile)
        out=self.root/'selected'
        finalize_profile(jobfile,out)
        with (out/'train.jsonl').open('a') as stream:
            stream.write(' ')
        with self.assertRaisesRegex(ValueError,'proof changed'):
            verify_selection(out)

    def test_partial_query_is_not_profiled_as_a_subset_of_its_states(self):
        annotation=read(self.f.raw/'annotations/task_1.json')
        annotation['tracks'].append(self.f.track(90,qid='3',lid=52,
            shapes=[self.f.shape(900+i,i) for i in range(44)]))
        self.f.write(self.f.raw/'annotations/task_1.json',annotation)
        self.build,_=self.f.build('new-raw',splits=['train'])
        materialize(self.build,videos_root=self.videos,extractor_factory=self.extractor_factory)
        proof=read(self.adapter/'SAYCAN_STAGE.json')
        proof['source_file']=str(self.build/'frame_sft_train.json')
        proof['source_sha256']=sha(self.build/'frame_sft_train.json')
        self.f.write(self.adapter/'SAYCAN_STAGE.json',proof)
        jobfile=self.prepare()
        job=read(jobfile)
        self.assertEqual(job['queries'],2)
        self.assertEqual({q['query_id'] for q in read(job['query_inputs_path'])},{'1','2'})
        excluded=read(Path(job['output'])/'structural_exclusions.json')
        self.assertEqual(excluded[0]['query_id'],'3')
        self.assertEqual(excluded[0]['reason'],'incomplete_positive_query_due_to_unreachable_or_allGT')


if __name__=='__main__':
    unittest.main()
