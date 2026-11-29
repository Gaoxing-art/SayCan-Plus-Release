"""Native LLaMA-Factory CE with audited labels, language LoRA and fresh SFT lineage."""
import argparse,json,hashlib,os
from pathlib import Path

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(jobfile):
 import sys
 sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
 from core.training.preparation import verify_job
 directory=Path(jobfile).resolve().parent;j=verify_job(jobfile);cfg=read(directory/'config.json')
 if sha(directory/'config.json')!=j['config_sha256']or sha(directory/'data/train.json')!=j['dataset_sha256']:raise ValueError('Prepared inputs changed')
 if int(os.environ.get('WORLD_SIZE','1'))!=j['world_size']:raise ValueError('Wrong distributed world size')
 import torch
 from peft import get_peft_model_state_dict
 from safetensors.torch import load_file
 from transformers import TrainerCallback
 from llamafactory.train.tuner import run_exp
 import llamafactory.train.sft.workflow as workflow
 raw=read(directory/'data/train.json');native=workflow.get_dataset
 def audited_dataset(*args,**kwargs):
  result=native(*args,**kwargs);ds=result['train_dataset'];tokenizer=kwargs['tokenizer']
  if len(ds)!=len(raw):raise ValueError('Dataset filtering changed the frozen training pool')
  for example,record in zip(ds,raw):
   labels=list(example['labels']);ids=list(example['input_ids']);positions=[i for i,v in enumerate(labels)if v!=-100]
   if not positions or positions!=list(range(positions[0],len(ids)))or len(ids)>=cfg['cutoff_len']:raise ValueError('Truncated or mis-masked supervision')
   decoded=tokenizer.decode([v for v in labels if v!=-100],skip_special_tokens=False)
   if decoded!=record['messages'][-1]['content']+'<|im_end|>\n':raise ValueError('Assistant target changed')
   if list(example['images'])!=record['images']:raise ValueError('Image ordering changed')
   if j['stage']=='frame_sft2'and set(json.loads(record['messages'][-1]['content']))!={'frame_id'}:raise ValueError('Frame-only supervision violated')
  return result
 workflow.get_dataset=audited_dataset
 class Audit(TrainerCallback):
  def on_train_begin(self,args,state,control,model=None,**kwargs):
   trainable={n:p for n,p in model.named_parameters()if p.requires_grad}
   if not trainable or any('.lora_'not in n or 'language_model.layers.'not in n for n in trainable):raise ValueError('Only language LoRA may train')
   if state.global_step!=0:raise ValueError('Fresh staged recipe requires step0')
   if j['stage']=='frame_sft2':
    p=Path(cfg['adapter_name_or_path']);saved=load_file(str(p/'adapter_model.safetensors'),device='cpu');live=get_peft_model_state_dict(model)
    if sha(p/'adapter_model.safetensors')!=j['image_parent_sha256']or set(saved)!=set(live)or not all(torch.equal(saved[n],live[n].detach().cpu())for n in saved):raise ValueError('SFT2 did not inherit exact SFT1 tensors')
   elif any(torch.count_nonzero(p).item()!=0 for n,p in trainable.items()if '.lora_B.'in n):raise ValueError('SFT1 must start from the backbone')
   expected=j['expected_updates']
   if state.max_steps!=expected:raise ValueError(f'Native update budget differs: {state.max_steps} vs {expected}')
  def on_save(self,args,state,control,**kwargs):
   if int(os.environ.get('RANK','0'))==0:
    p=Path(args.output_dir)/f'checkpoint-{state.global_step}'
    proof=dict(paper_recipe=j['paper_recipe'],paper_effective_batch=j['global_batch'],image_data_origin=j.get('image_data_origin'),stage=j['stage'],version=j['version'],step=state.global_step,expected_updates=j['expected_updates'],completed=state.global_step==j['expected_updates'],adapter_sha256=sha(p/'adapter_model.safetensors'),image_parent_sha256=j['image_parent_sha256'],dataset_sha256=j['dataset_sha256'],source_file=j['source_file'],source_sha256=j['source_sha256'],base_model_config_sha256=j['base_model_config_sha256'],native_assistant_CE=True)
    (p/'SAYCAN_STAGE.json').write_text(json.dumps(proof,indent=2)+'\n')
 run_exp(args=cfg,callbacks=[Audit()])
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);main(p.parse_args().job)
