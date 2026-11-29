"""CPU tests of real difficulty-generation plumbing, without loading any model."""
import copy
import importlib.machinery
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from core.data_preparation import profile_worker as worker
from core.inference.frame_contract import parse_frame


THINK_END=5
EOS=2


class ProcessorList(list):
    def __call__(self,input_ids,scores):
        for processor in self:scores=processor(input_ids,scores)
        return scores


class Inputs(dict):
    def to(self,device):
        if str(device)!='cpu':raise AssertionError('The profile unit test must never use CUDA')
        return self


class Tokenizer:
    unk_token_id=99
    def convert_tokens_to_ids(self,token):return THINK_END if token=='</think>' else self.unk_token_id
    def decode(self,tokens,skip_special_tokens=True):
        vocabulary={10:'<think>reason',11:'continued reasoning',THINK_END:'</think>',
                    20:'{"frame_id":"F000"}',21:'{"frame_id":"F002"}',22:'extra text'}
        return ''.join(vocabulary.get(int(token),'UNEXPECTED_PROMPT_TOKEN') for token in tokens
                       if int(token) not in {0,EOS,7})


class Processor:
    def __init__(self,width=6,*,bad_grid=None,truncated=False,bad_mask=None,empty_pixels=False,prompt_think_end=False):
        self.width=width;self.bad_grid=bad_grid;self.truncated=truncated;self.bad_mask=bad_mask
        self.empty_pixels=empty_pixels;self.prompt_think_end=prompt_think_end
        self.tokenizer=Tokenizer();self.calls=[];self.last=None

    def apply_chat_template(self,messages,**kwargs):
        self.calls.append(dict(kwargs));batch=len(messages);ids=[];mask=[]
        for row in range(batch):
            length=max(1,self.width-row%3);padding=self.width-length
            ids.append([0]*padding+[100+row]*length);mask.append([0]*padding+[1]*length)
        if self.prompt_think_end:ids[0][-1]=THINK_END
        if self.bad_mask=='right':mask[0]=[1]*(self.width-1)+[0]
        if self.bad_mask=='nonbinary':mask[0][0]=2
        count=sum(part.get('type')=='image' for chat in messages for message in chat
                  for part in message['content'] if isinstance(message['content'],list))
        if self.bad_grid=='batch':count=batch
        grid=torch.tensor([[1,2,2]]*count,dtype=torch.long)
        if self.bad_grid=='nonpositive':grid[0,0]=0
        result=Inputs(input_ids=torch.tensor(ids,dtype=torch.long),attention_mask=torch.tensor(mask,dtype=torch.long),
                      image_grid_thw=grid,pixel_values=torch.ones((max(count,1)*4,3)))
        if self.empty_pixels:result['pixel_values']=torch.empty((0,3))
        if self.bad_mask=='shape':result['attention_mask']=result['attention_mask'][:,:-1]
        if self.truncated:result['num_truncated_tokens']=torch.tensor([1]+[0]*(batch-1))
        self.last=result
        return result


class Model:
    def __init__(self,*,suffixes=None,corrupt=None,hook=None,eos=EOS):
        self.generation_config=SimpleNamespace(eos_token_id=eos)
        self.suffixes=suffixes;self.corrupt=corrupt;self.hook=hook;self.calls=[]

    def generate(self,**kwargs):
        self.calls.append(kwargs)
        prefix=kwargs['input_ids'].repeat_interleave(kwargs['num_return_sequences'],dim=0)
        if self.hook:self.hook(prefix,kwargs['logits_processor'])
        suffixes=self.suffixes or [[10,THINK_END,20+(i%2),EOS] for i in range(len(prefix))]
        if len(suffixes)==1 and len(prefix)>1:suffixes=suffixes*len(prefix)
        width=max(len(row) for row in suffixes)
        suffix=torch.tensor([row+[0]*(width-len(row)) for row in suffixes],dtype=torch.long)
        if len(suffix)!=len(prefix):prefix=prefix[:len(suffix)]
        out=torch.cat([prefix,suffix],dim=1)
        if self.corrupt=='order':out=out.flip(0)
        if self.corrupt=='prefix':out[0,0]=77
        if self.corrupt=='cardinality':out=out[:-1]
        return out


def queries(count=4):
    result=[]
    for i in range(count):
        images=[f'/synthetic/profile/query-{i}/image-{j}.png' for j in range(i%3+1)]
        result.append(dict(record_id=f'query-{i}',images=images,messages=[
            dict(role='system',content='Select a frame.'),
            dict(role='user',content=[dict(type='image',image=p) for p in images])]))
    return result


class ProfileWorker(unittest.TestCase):
    def setUp(self):
        fake=ModuleType('transformers');fake.__spec__=importlib.machinery.ModuleSpec('transformers',loader=None)
        fake.LogitsProcessor=object;fake.LogitsProcessorList=ProcessorList
        self.transformers=patch.dict(sys.modules,{'transformers':fake});self.transformers.start()
        self.addCleanup(self.transformers.stop)
        self.generation=dict(max_prompt_tokens=12,thinking_token_budget=2,max_new_tokens=8,
                             sample_n=4,seed=17,temperature=.9,top_p=.95)

    def generate(self,model=None,processor=None,rows=None,sample=False,**generation):
        model=model or Model();processor=processor or Processor();rows=rows if rows is not None else queries()
        config={**self.generation,**generation}
        # torch.manual_seed normally also schedules CUDA seeding. This fixture
        # intentionally touches only the CPU default generator.
        with patch.object(torch,'manual_seed',side_effect=lambda seed:torch.random.default_generator.manual_seed(seed)):
            result=worker.generate_outputs(model,processor,rows,config,sample=sample,device='cpu')
        return result,model,processor

    def test_four_greedy_rows_crop_the_common_left_padded_prompt_width(self):
        result,model,processor=self.generate()
        self.assertEqual(len(result),4)
        self.assertTrue(all(row['generation_valid'] for row in result))
        self.assertTrue(all('UNEXPECTED_PROMPT_TOKEN' not in row['raw_output'] for row in result))
        self.assertEqual(result[0]['raw_output'],'<think>reason</think>{"frame_id":"F000"}')
        self.assertEqual(result[1]['raw_output'],'<think>reason</think>{"frame_id":"F002"}')
        call=model.calls[0];self.assertIs(call['do_sample'],False)
        self.assertEqual(call['num_return_sequences'],1)
        self.assertEqual(call['input_ids'].shape[0],4)
        self.assertFalse(processor.calls[0]['truncation']);self.assertTrue(processor.calls[0]['enable_thinking'])

    def test_one_query_produces_four_sampled_answers_with_one_shared_prefix(self):
        result,model,_=self.generate(rows=queries(1),sample=True)
        self.assertEqual(len(result),4)
        call=model.calls[0];self.assertTrue(call['do_sample'])
        self.assertEqual(call['num_return_sequences'],4)
        self.assertEqual(call['temperature'],.9);self.assertEqual(call['top_p'],.95);self.assertEqual(call['top_k'],0)

    def test_sampling_multiple_queries_together_is_rejected(self):
        model=Model()
        with self.assertRaises(ValueError):self.generate(model=model,rows=queries(2),sample=True)
        self.assertEqual(model.calls,[])

    def test_thinking_cap_is_per_row_even_when_another_row_already_closed(self):
        observed=[]
        def hook(prefix,processors):
            generated=torch.tensor([[THINK_END,10],[10,11],[THINK_END,10],[10,11]])
            scores=torch.zeros((4,32));actual=processors(torch.cat([prefix,generated],dim=1),scores)
            observed.append(actual)
        self.generate(model=Model(hook=hook))
        actual=observed[0]
        self.assertTrue(torch.isfinite(actual[0]).all());self.assertTrue(torch.isfinite(actual[2]).all())
        for row in [1,3]:
            self.assertEqual(actual[row,THINK_END].item(),0)
            self.assertEqual(torch.isfinite(actual[row]).sum().item(),1)

    def test_prompt_think_end_does_not_close_the_generated_thinking_region(self):
        def hook(prefix,processors):
            generated=torch.tensor([[10,11]]*len(prefix));scores=torch.zeros((len(prefix),32))
            actual=processors(torch.cat([prefix,generated],dim=1),scores)
            self.assertTrue(all(torch.isfinite(row).sum().item()==1 for row in actual))
        self.generate(model=Model(hook=hook),processor=Processor(prompt_think_end=True))

    def test_thinking_below_cap_is_not_forced(self):
        def hook(prefix,processors):
            actual=processors(torch.cat([prefix,torch.tensor([[10]]*len(prefix))],dim=1),torch.zeros((len(prefix),32)))
            self.assertTrue(torch.equal(actual,torch.zeros_like(actual)))
        self.generate(model=Model(hook=hook))

    def test_eos_at_limit_is_valid_and_missing_or_beyond_cap_is_invalid(self):
        result,_,_=self.generate(model=Model(suffixes=[[10,THINK_END,20,EOS],[10,THINK_END,20,EOS],
            [10]*8,[10,THINK_END]+[11]*6+[EOS]]))
        self.assertEqual([row['generation_valid'] for row in result],[True,True,False,False])
        exact,_,_=self.generate(rows=queries(1),model=Model(suffixes=[[10,THINK_END]+[11]*4+[20,EOS]]))
        self.assertTrue(exact[0]['generation_valid']);self.assertEqual(exact[0]['tokens'],8)

    def test_plain_json_allowed_but_reasoning_body_json_is_not_extracted_as_answer(self):
        result,_,_=self.generate(rows=queries(1),model=Model(suffixes=[[20,EOS]]))
        frames=[dict(sample_id='F000',original_frame_idx=10)]
        self.assertTrue(parse_frame(worker._final(result[0]['raw_output']),frames)['valid'])
        result,_,_=self.generate(rows=queries(1),model=Model(suffixes=[[10,20,EOS]]))
        self.assertTrue(result[0]['generation_valid'])
        self.assertFalse(parse_frame(worker._final(result[0]['raw_output']),frames)['valid'])

    def test_vision_grid_counts_all_images_in_the_batch_not_just_rows(self):
        rows=queries();expected=sum(len(q['images']) for q in rows)
        _,_,processor=self.generate(rows=rows)
        self.assertNotEqual(expected,len(rows))
        self.assertEqual(processor.last['image_grid_thw'].shape,(expected,3))
        model=Model()
        with self.assertRaises(ValueError):self.generate(model=model,processor=Processor(bad_grid='batch'),rows=rows)
        self.assertEqual(model.calls,[])

    def test_empty_pixels_or_nonpositive_vision_grid_are_rejected_before_generate(self):
        for processor in [Processor(bad_grid='nonpositive'),Processor(empty_pixels=True)]:
            model=Model()
            with self.assertRaises(ValueError):self.generate(model=model,processor=processor)
            self.assertEqual(model.calls,[])

    def test_prompt_limit_and_truncation_are_checked_before_model(self):
        for processor in [Processor(width=13),Processor(truncated=True)]:
            model=Model()
            with self.assertRaises(ValueError):self.generate(model=model,processor=processor)
            self.assertEqual(model.calls,[])
        result,_,_=self.generate(processor=Processor(width=12))
        self.assertTrue(result[0]['generation_valid'])

    def test_attention_shape_binary_and_left_padding_are_enforced(self):
        for mode in ['shape','right','nonbinary']:
            with self.subTest(mode=mode):
                model=Model()
                with self.assertRaises(ValueError):self.generate(model=model,processor=Processor(bad_mask=mode))
                self.assertEqual(model.calls,[])

    def test_generation_cardinality_prompt_and_order_corruption_are_rejected(self):
        for mode in ['cardinality','prefix','order']:
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):self.generate(model=Model(corrupt=mode))
        with self.assertRaises(ValueError):
            self.generate(model=Model(corrupt='cardinality'),rows=queries(1),sample=True)

    def test_explicit_eos_configuration_is_required(self):
        with self.assertRaises(ValueError):self.generate(model=Model(eos=[]))
        result,_,_=self.generate(rows=queries(1),model=Model(suffixes=[[10,THINK_END,20,7]],eos=[EOS,7]))
        self.assertTrue(result[0]['generation_valid'])


if __name__=='__main__':unittest.main()
