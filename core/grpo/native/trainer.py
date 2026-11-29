"""Two-round verification; policy training contains only original first answers."""
import collections
import copy
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from core.grpo.native.common import read,rows,atomic,canonical
from core.grpo.native.protocol import branch,seed_for,trajectory_log
from core.grpo.native.losses import first_advantages,verification_advantages
from core.grpo.native.frame_reward import contract,final_answer
from core.grpo.native.budget import can_start_step


def meta(config):
    return {'min_pixels':config.data.min_pixels,'max_pixels':config.data.max_pixels,
            'video_fps':config.data.video_fps,'temperature':config.worker.rollout.temperature}


def generate(trainer,batch,n):
    from verl.protocol import pad_dataproto_to_divisor,unpad_dataproto
    gen=batch.pop(batch_keys=['input_ids','attention_mask','position_ids'],
                  non_tensor_batch_keys=['raw_prompt_ids','multi_modal_data','sampling_seed'])
    gen.meta_info=dict(meta(trainer.config),n=n)
    padded,pad=pad_dataproto_to_divisor(gen,trainer.actor_rollout_ref_wg.world_size)
    output=trainer.actor_rollout_ref_wg.generate_sequences(padded)
    # Count work BEFORE dropping transport-only duplicate generations.
    generated=len(output);generated_tokens=int(output.batch['response_mask'].sum())
    vision_tokens=int(padded.batch['attention_mask'].sum())
    output=unpad_dataproto(output,pad*n)
    repeated=batch.repeat(n,interleave=True).union(output)
    repeated.meta_info=meta(trainer.config)
    return repeated,{'generated_responses':generated,'generated_tokens':generated_tokens,
                     'prompt_tokens_prefill':vision_tokens,'padding_generations':pad*n}


def decode_score(trainer,data):
    values=[];parsed=[]
    for i in range(len(data)):
        ids=data.batch['responses'][i,:int(data.batch['response_mask'][i].sum())].tolist()
        text=trainer.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        b=json.loads(data.non_tensor_batch['ground_truth'][i])
        p=contract().parse_frame(final_answer(text),b['manifest']['frames'])
        values.append(int(contract().frame_hit(b,p)));parsed.append(p)
    return values,parsed


def collect(trainer,manifest,raw_byid):
    from verl.protocol import DataProto,pad_dataproto_to_divisor
    from verl.utils.dataset import collate_fn
    try:raw=next(trainer.data_iterator)
    except StopIteration:
        trainer.data_iterator=iter(trainer.train_dataloader);raw=next(trainer.data_iterator)
    prompts=DataProto.from_single_dict(raw,meta_info=meta(trainer.config));assert len(prompts)==8
    ids=[str(x)for x in prompts.non_tensor_batch['record_id']]
    uid=[canonical([manifest['seed'],trainer.global_step,j,r])for j,r in enumerate(ids)]
    prompts.non_tensor_batch['uid']=np.array(uid,dtype=object)
    prompts.non_tensor_batch['sampling_seed']=np.array([seed_for(manifest['seed'],trainer.global_step,r,j,1)for j,r in enumerate(ids)],dtype=object)
    group_size=manifest['group_size'];root_count=8*group_size
    assert group_size in (4,8)and (manifest['variant']!='B'or group_size==4)
    first,first_cost=generate(trainer,prompts,group_size);assert len(first)==root_count
    r1,parsed=decode_score(trainer,first)
    first.batch['loss_weight']=torch.ones(root_count)
    first.batch['turn']=torch.ones(root_count,dtype=torch.int64)
    children=[];roots=[];ledger=[]
    blocked={(r['record_id'],r['frame_id'])for r in manifest.get('blocked_interventions',[])}
    if manifest['variant']in ('B','C'):
        for i,p in enumerate(parsed):
            rid=str(first.non_tensor_batch['record_id'][i])
            allowed=(rid,p['frame_id'])not in blocked and (rid,'*')not in blocked
            decision=branch(raw_byid[rid],p['frame_id'],intervention_allowed=allowed)
            assert decision['first_reward']==r1[i]
            if manifest['variant']=='C' and r1[i]:
                decision.update(second_valid=False,child_row=None,removed_frame_id=None,
                                remaining_GT_ids=None,remaining_frame_count=None,remaining_GT_count=None,
                                semantic_context_preservation_verified=False,child_view_sha256=None,
                                reason='CORRECT_FIRST_NO_RETURN')
            log={k:v for k,v in decision.items()if k!='child_row'}
            log.update(record_id=rid,root_index=i,first_frame_id=p['frame_id'],second_reward=None)
            if decision['second_valid']:
                # Re-tokenize/reprocess the actual pruned images; never slice old tokens/KV.
                ds=copy.copy(trainer.train_dataloader.dataset);ds.dataset=[decision['child_row']]
                # Identical pruned views may share only their immutable pixel
                # preprocessing. Root-specific seeds still give independent draws.
                example=ds[0];example['uid']=canonical([uid[i//group_size],decision['child_view_sha256']])
                example['sampling_seed']=seed_for(manifest['seed'],trainer.global_step,rid,i,2)
                children.append(example);roots.append(i)
            ledger.append(log)
    second_cost={'generated_responses':0,'generated_tokens':0,'prompt_tokens_prefill':0,'padding_generations':0}
    r2=[]
    if children:
        child=DataProto.from_single_dict(collate_fn(children),meta_info=meta(trainer.config))
        second,second_cost=generate(trainer,child,1)
        r2,parsed2=decode_score(trainer,second)
        for root,c,p in zip(roots,r2,parsed2):
            ledger[root].update(second_reward=c,second_frame_id=p['frame_id'],
                                log_score=float(r1[root])if manifest['variant']=='C' else trajectory_log(r1[root],c,True,manifest['aux_weight']))
    if manifest['variant']=='B':
        base,credit,final=verification_advantages(r1,[b['second_reward']for b in ledger],
            [b['second_valid']for b in ledger],group_size,manifest['aux_weight'])
        for i,b in enumerate(ledger):
            b.update(accuracy_advantage=float(base[i]),verification_credit=float(credit[i]),
                verification_adjustment=float(manifest['aux_weight']*credit[i]),
                final_first_advantage=float(final[i]))
    else:
        assert manifest['aux_weight']==0 or manifest['variant']=='C'
        base=first_advantages(r1,group_size);credit=torch.zeros_like(base);final=base.clone()
    first.batch['accuracy_advantage']=base
    first.batch['verification_credit']=credit
    first.batch['turn_advantage']=final
    # Child tensors never reach any policy/reference forward or optimizer.
    training=first;return_audit=[]
    if manifest['variant']=='C':
        from core.grpo.native.correction_batches import attach
        training,return_audit=attach(trainer,first,ledger,raw_byid,uid,group_size)
        for j,record in enumerate(return_audit):
            ledger[j*group_size]['correction_return']=record
    actual_rows=len(training)
    combined,training_pad=pad_dataproto_to_divisor(training,trainer.actor_rollout_ref_wg.world_size)
    if training_pad:
        combined.batch['loss_weight'][-training_pad:]=0
        combined.batch['turn'][-training_pad:]=0
        if manifest['variant']=='C':combined.batch['correction_weight'][-training_pad:]=0
    combined.meta_info=dict(meta(trainer.config),root_denominator=root_count,
        root_group_size=group_size,original_only=True,credit_rule='signed_verification_v1',
        update_micro_batch_per_device=manifest['update_micro_batch_per_device'])
    if manifest['variant']=='C':
        combined.meta_info.update(correction_eta=manifest['aux_weight'],correction_denominator=8,
            credit_rule='original_grpo_plus_answer_only_correction_return_v1')
    groups=np.array(r1).reshape(8,group_size);counts=groups.sum(-1)
    costs={k:first_cost[k]+second_cost[k]for k in first_cost}
    costs.update(root_responses=root_count,second_valid_responses=len(children),
                 actual_training_rows=actual_rows,training_padding_rows=training_pad,
                 all_zero_groups=int((counts==0).sum()),all_one_groups=int((counts==group_size).sum()),
                 mixed_groups=int(((counts>0)&(counts<group_size)).sum()),first_hits=sum(r1),
                 invalid_first=sum(not p['valid']for p in parsed),
                 first_reward_by_group=counts.tolist(),second_hits=sum(r2),
                 wrong_to_right=sum(x['first_reward']==0 and x['second_reward']==1 for x in ledger),
                 correct_to_right=sum(x['first_reward']==1 and x['second_reward']==1 for x in ledger),
                 wrong_second_branches=sum(x['first_reward']==0 and x['second_valid'] for x in ledger),
                 correct_second_branches=sum(x['first_reward']==1 and x['second_valid'] for x in ledger),
                 terminal_unique_GT=sum(x['reason']=='UNIQUE_GT_SUCCESS_TERMINAL'for x in ledger),
                 response_at_total_cap=int((first.batch['response_mask'].sum(-1)>=1536).sum()),
                 original_policy_rows=root_count,second_policy_rows=0,
                 verification_positive=int((credit>0).sum()),verification_negative=int((credit<0).sum()),
                 first_accuracy_nonzero=int((base!=0).sum()),first_final_nonzero=int((final!=0).sum()))
    if manifest['variant']=='C':
        costs.update(original_return_rows=actual_rows-root_count,
            corrected_source_windows=sum(bool(x['targets'])for x in return_audit),
            correction_weight_sum=float(combined.batch['correction_weight'].sum()),
            correction_eta=manifest['aux_weight'])
    return combined,costs,ledger,ids


def pause_requested(manifest):
    path=manifest.get('control_file')
    return bool(path and Path(path).exists()and read(path).get('pause_after_current_step',False))


def fit(self):
    from verl.trainer.metrics import reduce_metrics
    manifest=read(os.environ['VIG_FRAME_RUN_MANIFEST']);report=Path(manifest['report_dir'])
    self.global_step=0;self._load_checkpoint();self.data_iterator=iter(self.train_dataloader)
    raw={r['record_id']:r for r in rows(manifest['train_file'])}
    timings=[];cumulative=collections.Counter();interrupted=False
    # Preserve cumulative cost if extending this exact run.
    if manifest['resume_path']:
        previous=read(Path(manifest['resume_path'])/'TRAINING_STATE.json')
        cumulative.update(previous['cumulative']);timings=previous['recent_step_seconds']
    while self.global_step<manifest['max_steps']:
        if pause_requested(manifest):
            interrupted=True;break
        estimate=max(timings[-3:],default=600 if manifest['variant']=='B'else 360)
        if not can_start_step(manifest['deadline'],estimate,save_seconds=manifest['save_buffer_seconds']):
            interrupted=True;break
        started=time.monotonic();self.global_step+=1
        self.actor_rollout_ref_wg.prepare_rollout_engine()
        try:batch,metrics,ledger,ids=collect(self,manifest,raw)
        finally:self.actor_rollout_ref_wg.release_rollout_engine()
        collected=time.monotonic();self._balance_batch(batch,metrics={})
        batch.meta_info['global_token_num']=batch.batch['attention_mask'].sum(-1).tolist()
        batch=batch.union(self.actor_rollout_ref_wg.compute_log_probs(batch));old_done=time.monotonic()
        batch=batch.union(self.actor_rollout_ref_wg.compute_ref_log_probs(batch));ref_done=time.monotonic()
        if self.global_step==1 and not manifest['resume_path']:
            action=batch.batch['policy_action_mask'].bool()
            assert float((batch.batch['old_log_probs'][action]-batch.batch['ref_log_probs'][action]).abs().max())<=1e-5,'Initial actor/reference forward mismatch'
        result=self.actor_rollout_ref_wg.update_actor(batch)
        actor_metrics=reduce_metrics(result.non_tensor_batch)
        assert actor_metrics['actor/optimizer_updates']==1
        elapsed=time.monotonic()-started;timings.append(elapsed)
        cumulative.update({k:metrics[k]for k in ['generated_responses','generated_tokens','prompt_tokens_prefill','padding_generations','root_responses','second_valid_responses']})
        cumulative['optimizer_updates']+=1;cumulative['root_window_exposures']+=8
        info={'step':self.global_step,'variant':manifest['variant'],'original_record_ids':ids,
              'metrics':metrics,'actor_metrics':actor_metrics,'cumulative':dict(cumulative),
              'timing_seconds':{'collection':collected-started,'old':old_done-collected,
                 'reference':ref_done-old_done,'update':time.monotonic()-ref_done,'step_excluding_save':elapsed},
              'branches':ledger,'train_sha256':manifest['train_sha256'],'protocol_sha256':manifest['protocol_sha256']}
        atomic(report/'steps'/f'step{self.global_step:04d}.json',info)
        print(json.dumps({k:v for k,v in info.items()if k!='branches'}),flush=True)
        if self.global_step in manifest['save_steps'] or pause_requested(manifest) or not can_start_step(manifest['deadline'],max(timings[-3:]),save_seconds=manifest['save_buffer_seconds']):
            self._ab_training_state={'cumulative':dict(cumulative),'recent_step_seconds':timings[-3:]}
            tick=time.monotonic();self._save_checkpoint()
            state={'cumulative':dict(cumulative),'recent_step_seconds':timings[-3:],
                   'deadline_stop':self.global_step<manifest['max_steps']}
            # TRAINING_STATE is sealed into COMMITTED by the checkpoint hook.
            info['checkpoint_seconds']=time.monotonic()-tick;atomic(report/'steps'/f'step{self.global_step:04d}.json',info)
    if self.global_step>manifest['start_step']:
        cp=Path(manifest['output_dir'])/f'global_step_{self.global_step}'
        if not (cp/'TRAINING_STATE.json').exists():
            self._ab_training_state={'cumulative':dict(cumulative),'recent_step_seconds':timings[-3:]}
            self._save_checkpoint()
    atomic(report/'TRAINING_FINISHED.json',{'status':'PAUSED_BY_USER'if pause_requested(manifest)else('BUDGET_STOP'if interrupted else'PASS'),
        'step':self.global_step,'cumulative':dict(cumulative),'automatic_validation_or_Test_calls':0})


def install():
    from verl.trainer.ray_trainer import RayPPOTrainer
    RayPPOTrainer.fit=fit
