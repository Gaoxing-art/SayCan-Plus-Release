"""New Qwen naming contracts with fake subprocesses/models; no real GPU/model."""
from contextlib import nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from core.augmentation import naming
from core.augmentation import naming_worker as worker


class Vector(list):
    def tolist(self):return list(self)


class Tensor(list):
    @property
    def shape(self):return (len(self),len(self[0]))
    def __getitem__(self,index):
        value=super().__getitem__(index)
        return Vector(value)if isinstance(index,int)else value


class Batch(dict):
    def to(self,device):self.device=device;return self


class Tokenizer:
    def __init__(self):
        self.pad_token_id=None;self.eos_token_id=99;self.eos_token='<eos>';self.padding_side='right'
    def decode(self,ids,skip_special_tokens=True):
        words={1:'cup',2:'bowl',3:'READY'}
        return ' '.join(words.get(i,'PROMPT')for i in ids if i!=99)


class Processor:
    def __init__(self):self.tokenizer=Tokenizer();self.templates=[];self.batches=[]
    def apply_chat_template(self,messages,**kwargs):
        self.templates.append((messages,kwargs));return 'new image and bbox only'
    def __call__(self,**kwargs):
        self.batches.append(kwargs);n=len(kwargs['text']);width=n+1
        values=[[99]*(width-(i+1))+[10]*(i+1)for i in range(n)]
        return Batch(input_ids=Tensor(values),attention_mask=Tensor([[0]*(width-(i+1))+[1]*(i+1)for i in range(n)]),
                     image_grid_thw=Tensor([[1,2,2]for _ in range(n)]),pixel_values=Tensor([[0.0]for _ in range(4*n)]))


class Model:
    def __init__(self,responses=None,fail=False):
        self.responses=responses or [[1,99]]*100;self.cursor=0;self.calls=[];self.fail=fail
        self.generation_config=types.SimpleNamespace(eos_token_id=[99],pad_token_id=None)
        self.config=types.SimpleNamespace(model_type='qwen3_5',text_config=dict(naming.EXPECTED_TEXT_CONFIG))
    def eval(self):return self
    def requires_grad_(self,value):self.requires_grad=value;return self
    def generate(self,**kwargs):
        self.calls.append(kwargs)
        if self.fail:raise RuntimeError('synthetic generation failure')
        prompts=kwargs['input_ids'];responses=self.responses[self.cursor:self.cursor+len(prompts)]
        self.cursor+=len(prompts);tail=max(len(x)for x in responses)
        return Tensor([list(p)+r+[kwargs['pad_token_id']]*(tail-len(r))for p,r in zip(prompts,responses)])


def fake_torch():
    module=types.ModuleType('torch');module.bfloat16='synthetic-bfloat16';module.seeds=[]
    module.inference_mode=nullcontext;module.manual_seed=lambda x:module.seeds.append(x)
    module.cuda=types.SimpleNamespace(is_available=lambda:True,device_count=lambda:1)
    return module


class GeneratedNaming(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
        self.run=self.base/'run';self.run.mkdir();self.model=self.base/'model';self.model.mkdir()
        (self.model/'config.json').write_text(json.dumps(dict(model_type='qwen3_5',architectures=['Qwen3_5ForConditionalGeneration'],
                                                            text_config=dict(naming.EXPECTED_TEXT_CONFIG))))
        (self.model/'model.safetensors').write_bytes(b'synthetic weight metadata only')
        config=dict(mode='qwen27b_generate',python=sys.executable,model_path=str(self.model),model_revision='synthetic revision',
                    batch_size=4,max_new_tokens=4,do_sample=False,temperature=1.0,top_p=1.0,enable_thinking=False)
        self.manifest=dict(run_id='a'*32,protocol_hash='b'*64,config=dict(naming=config,seed=7))
        self.rows=[]
        for i in range(5):
            relative=f'media/frames/task_1/frame_{i:08d}.png';path=self.run/relative;path.parent.mkdir(parents=True,exist_ok=True)
            image=Image.new('RGB',(16,12),(i*10,30,40));image.save(path)
            self.rows.append(dict(id='raw-'+str(i),task_id=1,query_id=str(i),object_id='1',category='READY'if i%2==0 else'ACTIONABLE',
                split='train',object_name=None,source_image_relative=relative,image_path=str(path),image_sha256=naming.sha(path),
                decoded_pixels_sha256=hashlib.sha256(image.tobytes()).hexdigest(),width=16,height=12,
                frame_index=i,bbox_pixel=[1,1,8,6],bbox_norm1000=[62.5,1000/12,500,500],
                query_text='SECRET_QUERY_NOT_FOR_NAMER',source_reason='SECRET_STATE_REASON',provenance=dict(selected_track_id='123')))
            image.close()

    @staticmethod
    def success(noun='cup'):
        return dict(status='success',object_name=noun,raw_response=noun,generated_tokens=2,
                    length_cap_hit=False,eos_found=True,error='')

    def fake_run(self,argv,**kwargs):
        spec=naming.read(argv[argv.index('--spec')+1]);done={x['id']for x in naming.collect_results(spec)}
        for row in spec['rows']:
            if row['id']not in done:naming.write_result(spec,row,self.success())
        return types.SimpleNamespace(returncode=0)

    def generate(self,side_effect=None,rows=None):
        with patch.object(naming.subprocess,'run',side_effect=side_effect or self.fake_run)as called:
            value=naming.generate_names(self.run,self.manifest,rows or self.rows,execute=True)
        return value,called

    def test_default_never_launches_or_uses_a_historical_table(self):
        with patch.object(naming.subprocess,'run')as call:
            with self.assertRaises(naming.NamingRequired):naming.generate_names(self.run,self.manifest,self.rows)
            with self.assertRaises(naming.NamingRequired):naming.load_names(self.run,self.manifest,self.rows)
            call.assert_not_called()
        self.assertFalse((self.run/'naming').exists())

    def test_complete_same_run_is_shared_four_times_without_new_process(self):
        original=copy.deepcopy(self.rows);(named,excluded),call=self.generate()
        self.assertEqual(call.call_count,1);self.assertEqual(len(named),5);self.assertEqual(excluded,[])
        self.assertEqual(self.rows,original)
        for _ in range(4):
            with patch.object(naming.subprocess,'run')as again:
                cached=naming.load_names(self.run,self.manifest,self.rows)
                self.assertEqual(cached,(named,excluded));again.assert_not_called()
        for before,after in zip(self.rows,named):
            self.assertEqual(before['frame_index'],after['frame_index']);self.assertEqual(before['bbox_pixel'],after['bbox_pixel'])
            self.assertFalse(after['naming_provenance']['old_names_reused'])

    def test_changed_source_configuration_or_results_fail_closed(self):
        self.generate();row=self.rows[0];path=Path(row['image_path']);old=path.read_bytes();path.write_bytes(old+b'changed')
        with self.assertRaisesRegex(ValueError,'binding/hash'):naming.load_names(self.run,self.manifest,self.rows)
        path.write_bytes(old)
        changed=copy.deepcopy(self.manifest);changed['config']['naming']['temperature']=0.5
        with self.assertRaisesRegex(ValueError,'contract changed'):naming.load_names(self.run,changed,self.rows)
        spec=naming.read(self.run/'naming/spec.json');record=naming._record_path(spec,spec['rows'][0]);value=naming.read(record)
        value['object_name']='bowl';record.write_text(json.dumps(value))
        with self.assertRaises(ValueError):naming.load_names(self.run,self.manifest,self.rows)

    def test_foreign_run_copy_and_external_cache_symlink_refused(self):
        self.generate();new=self.base/'other-run';new.mkdir();shutil.copytree(self.run/'media',new/'media');shutil.copytree(self.run/'naming',new/'naming')
        rows=copy.deepcopy(self.rows)
        for row in rows:row['image_path']=str(new/row['source_image_relative'])
        manifest=copy.deepcopy(self.manifest);manifest['run_id']='c'*32
        with self.assertRaisesRegex(ValueError,'contract changed'):naming.load_names(new,manifest,rows)
        shutil.rmtree(new/'naming');(new/'naming').symlink_to(self.run/'naming',target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'inside this run'):naming.load_names(new,manifest,rows)

    def test_partial_worker_failure_retains_completed_rows_without_fabricating_receipt(self):
        visits=[]
        def partial(argv,**kwargs):
            spec=naming.read(argv[-1]);row=spec['rows'][0];visits.append(row['id']);naming.write_result(spec,row,self.success())
            raise subprocess.CalledProcessError(1,argv)
        with patch.object(naming.subprocess,'run',side_effect=partial):
            with self.assertRaises(naming.NamingIncomplete):naming.generate_names(self.run,self.manifest,self.rows,execute=True)
        self.assertFalse((self.run/'naming/receipt.json').exists())
        def remainder(argv,**kwargs):
            spec=naming.read(argv[-1]);done={x['id']for x in naming.collect_results(spec)}
            for row in spec['rows']:
                if row['id']not in done:visits.append(row['id']);naming.write_result(spec,row,self.success())
        self.generate(remainder)
        self.assertEqual(sorted(visits),sorted(r['id']for r in self.rows))

    def test_worker_returning_too_few_results_is_incomplete(self):
        def one(argv,**kwargs):
            spec=naming.read(argv[-1]);naming.write_result(spec,spec['rows'][0],self.success())
        with patch.object(naming.subprocess,'run',side_effect=one):
            with self.assertRaises(naming.NamingIncomplete):naming.generate_names(self.run,self.manifest,self.rows,execute=True)
        self.assertFalse((self.run/'naming/receipt.json').exists())

    def test_metadata_preflight_supports_single_and_sharded_models_without_tensor_hash_claim(self):
        single=naming.preflight(self.manifest['config']['naming'])
        self.assertFalse(single['weights_content_hashed']);self.assertEqual(len(single['weight_file_metadata']),1)
        (self.model/'model.safetensors').unlink()
        for n in ['part1.safetensors','part2.safetensors']:(self.model/n).write_bytes(b'x')
        (self.model/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=dict(a='part1.safetensors',b='part2.safetensors'))))
        sharded=naming.preflight(self.manifest['config']['naming']);self.assertEqual(len(sharded['weight_file_metadata']),2)
        self.assertTrue(all('sha256'not in x for x in sharded['weight_file_metadata']))

    def test_model_type_batch_size_old_table_and_multigpu_refused(self):
        for key,value in [('mode','trusted_qwen27b_names'),('batch_size',1)]:
            config=copy.deepcopy(self.manifest['config']['naming']);config[key]=value
            with self.assertRaises(ValueError):naming.validate_config(config)
        (self.model/'config.json').write_text(json.dumps(dict(model_type='different_model')))
        with self.assertRaisesRegex(ValueError,'qwen3_5'):naming.preflight(self.manifest['config']['naming'])
        with self.assertRaisesRegex(ValueError,'Exactly one'):naming.generate_names(self.run,self.manifest,self.rows,execute=True,gpu='0,1')

    def test_another_qwen_size_cannot_be_mislabeled_as_27b(self):
        value=naming.read(self.model/'config.json');value['text_config']['hidden_size']=4096
        (self.model/'config.json').write_text(json.dumps(value))
        with patch.object(naming.subprocess,'run')as call:
            with self.assertRaisesRegex(ValueError,'Qwen27B text configuration'):
                naming.generate_names(self.run,self.manifest,self.rows,execute=True)
            call.assert_not_called()

    def test_offline_subprocess_environment_removes_secrets(self):
        values=dict(PATH='/bin',GR_API_KEY='synthetic-secret',HF_TOKEN='synthetic-token',SAYCAN_API_BASE='https://example.invalid',
                    OTHER_SECRET='x',URL='https://user:password@example.invalid')
        env=naming.clean_environment(values,self.run,'3')
        self.assertNotIn('GR_API_KEY',env);self.assertNotIn('HF_TOKEN',env);self.assertNotIn('OTHER_SECRET',env);self.assertNotIn('URL',env)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'3');self.assertEqual(env['HF_HUB_OFFLINE'],'1')
        self.assertEqual(env['HF_HOME'],str(self.run/'naming/offline_hf'))

    def fake_runtime(self,model,processor):
        module=types.ModuleType('transformers');loads=[]
        class ModelFactory:
            @staticmethod
            def from_pretrained(*args,**kwargs):loads.append(('model',args,kwargs));return model
        class ProcessorFactory:
            @staticmethod
            def from_pretrained(*args,**kwargs):loads.append(('processor',args,kwargs));return processor
        module.Qwen3_5ForConditionalGeneration=ModelFactory;module.AutoProcessor=ProcessorFactory
        return patch.dict(sys.modules,{'torch':fake_torch(),'transformers':module}),loads

    def test_real_worker_batch_path_padding_suffix_eos_cap_and_invalid_nouns(self):
        model=Model([[1,99],[2,2,99],[3,99],[1,1,1,1],[2,99]]);processor=Processor();runtime,loads=self.fake_runtime(model,processor)
        def launch(argv,**kwargs):
            with runtime,patch.dict(os.environ,kwargs['env'],clear=True):worker.run_spec(argv[-1])
        (named,excluded),_=self.generate(launch)
        self.assertEqual([len(c['input_ids'])for c in model.calls],[4,1])
        self.assertEqual(len(loads),2);self.assertEqual([x[0]for x in loads],['processor','model'])
        self.assertEqual(len(named),3);self.assertEqual(len(excluded),2)
        self.assertTrue(all(c['padding']is True and c['truncation']is False for c in processor.batches))
        self.assertTrue(all('temperature'not in c and 'top_p'not in c for c in model.calls))
        results=naming.read(self.run/'naming/results.json')
        self.assertEqual(results[0]['raw_response'],'cup');self.assertEqual(results[0]['generated_tokens'],2)
        self.assertEqual(results[1]['generated_tokens'],3);self.assertEqual(results[2]['error'],'state_or_non_name')
        self.assertTrue(results[3]['length_cap_hit']);self.assertEqual(results[3]['status'],'invalid')
        self.assertTrue(all('PROMPT'not in r['raw_response']for r in results))
        for messages,kwargs in processor.templates:
            text=json.dumps(messages);self.assertNotIn('SECRET_QUERY',text);self.assertNotIn('SECRET_STATE',text)
            self.assertFalse(kwargs['enable_thinking']);self.assertEqual(len(messages[1]['content']),2)
        self.assertTrue(all(x[2]['local_files_only']is True for x in loads))
        self.assertEqual(loads[1][2]['attn_implementation'],'sdpa')

    def test_sampling_parameters_are_explicit_when_enabled(self):
        self.manifest['config']['naming'].update(do_sample=True,temperature=0.7,top_p=0.8)
        model=Model();processor=Processor();runtime,_=self.fake_runtime(model,processor)
        def launch(argv,**kwargs):
            with runtime,patch.dict(os.environ,kwargs['env'],clear=True):worker.run_spec(argv[-1])
        self.generate(launch)
        self.assertTrue(all(c['do_sample']is True and c['temperature']==0.7 and c['top_p']==0.8 for c in model.calls))

    def test_batch_exception_is_terminal_for_batch_and_does_not_claim_completion(self):
        model=Model(fail=True);processor=Processor();runtime,_=self.fake_runtime(model,processor)
        def launch(argv,**kwargs):
            with runtime,patch.dict(os.environ,kwargs['env'],clear=True):worker.run_spec(argv[-1])
        with patch.object(naming.subprocess,'run',side_effect=launch):
            with self.assertRaises(naming.NamingIncomplete):naming.generate_names(self.run,self.manifest,self.rows,execute=True)
        spec=naming.read(self.run/'naming/spec.json');results=naming.collect_results(spec)
        self.assertEqual(len(model.calls),1);self.assertEqual(len(results),4)
        self.assertEqual({r['status']for r in results},{'error'});self.assertFalse((self.run/'naming/receipt.json').exists())
        with patch.object(naming.subprocess,'run')as again:
            with self.assertRaises(naming.NamingIncomplete):naming.generate_names(self.run,self.manifest,self.rows,execute=True)
            with self.assertRaises(naming.NamingIncomplete):naming.load_names(self.run,self.manifest,self.rows)
            again.assert_not_called()
        self.assertFalse((self.run/'naming/receipt.json').exists())

    def test_bad_processor_shapes_are_infrastructure_errors_not_name_exclusions(self):
        inputs=Processor()(text=['a','b'],images=[None,None])
        self.assertNotEqual(inputs['pixel_values'].shape[0],2)
        worker.validate_batch_inputs(inputs,2)
        for field,value in [('input_ids',Tensor([[1],[2],[3]])),('attention_mask',Tensor([[1],[1]])),
                            ('image_grid_thw',Tensor([[1,2,2]]))]:
            changed=copy.deepcopy(inputs);changed[field]=value
            with self.assertRaises(ValueError):worker.validate_batch_inputs(changed,2)


if __name__=='__main__':unittest.main()
