"""One original-window-only optimizer update with signed first-answer credit."""
import torch
from types import SimpleNamespace
from core.grpo.native.losses import local_loss
from core.grpo.native.correction_losses import correction_loss


def _select(data,indices):
    if hasattr(data,'index_select'):
        return data.index_select(indices)
    batch={k:v[indices]for k,v in data.batch.items()}
    non_tensor={k:v[indices]for k,v in getattr(data,'non_tensor_batch',{}).items()}
    return SimpleNamespace(batch=batch,non_tensor_batch=non_tensor)


def _micro_batches(data,size):
    """Keep rows with different temperatures out of the same forward pass."""
    turns=data.batch['turn'].detach().cpu().tolist()
    groups=([i for i,t in enumerate(turns)if t!=2],[i for i,t in enumerate(turns)if t==2])
    for indices in groups:
        for start in range(0,len(indices),size):
            selected=indices[start:start+size]
            micro=_select(data,selected)
            yield {**micro.batch,**micro.non_tensor_batch},turns[selected[0]]==2


def update_policy(self,data):
    assert self.config.ppo_epochs==1
    micro_batch=self.config.micro_batch_size_per_device_for_update
    assert micro_batch==data.meta_info['update_micro_batch_per_device']
    assert micro_batch in (4,8)
    denominator=data.meta_info['root_denominator']
    assert denominator in (32,64)and self.config.global_batch_size==denominator
    assert data.meta_info['original_only']and data.meta_info['root_group_size']*8==denominator
    correction='correction_eta'in data.meta_info
    allowed=(data.batch['turn']==1)|((data.batch['turn']==0)&(data.batch['loss_weight']==0))
    if correction:
        assert data.meta_info['correction_denominator']==8 and denominator==8*data.meta_info['root_group_size']
        allowed=allowed|((data.batch['turn']==2)&(data.batch['loss_weight']==0))
        assert bool((data.batch['correction_weight'][data.batch['turn']!=2]==0).all())
    assert bool(allowed.all())
    assert self.config.loss_avg_mode=='seq'and self.config.kl_coef==.01
    assert not self.config.dynamic_batching
    self.actor_module.train();self.actor_optimizer.zero_grad(set_to_none=True)
    metrics={'actor/pg_loss':[],'actor/kl_loss':[]}
    expected=len(data);processed=0;weighted_pg=0.;weighted_kl=0.;weighted_return=0.;return_rows=0
    for inputs,is_return in _micro_batches(data,micro_batch):
        mask=inputs['policy_action_mask']
        assert bool((mask<=inputs['response_mask']).all())
        assert is_return==bool(correction and bool((inputs['turn']==2).all()))
        logp=self._forward_micro_batch(inputs,temperature=1. if is_return else data.meta_info['temperature'])
        if is_return:
            loss,nll=correction_loss(logp,mask,inputs['correction_weight'],self.world_size,
                eta=data.meta_info['correction_eta'])
            weighted_return+=float((nll.detach()*inputs['correction_weight']).sum())*self.world_size/8
            return_rows+=int((inputs['correction_weight']>0).sum())
        else:
            loss,pg,kl=local_loss(logp,inputs['old_log_probs'],inputs['ref_log_probs'],
                inputs['turn_advantage'],mask,inputs['loss_weight'],denominator,self.world_size,
                self.config.kl_coef,self.config.clip_ratio_low)
            weighted_pg+=float((pg.detach()*inputs['loss_weight']).sum())*self.world_size/denominator
            weighted_kl+=float((kl.detach()*inputs['loss_weight']).sum())*self.world_size/denominator
            positive=inputs['loss_weight']>0
            metrics['actor/pg_loss'].extend(pg.detach()[positive].tolist())
            metrics['actor/kl_loss'].extend(kl.detach()[positive].tolist())
        assert bool(torch.isfinite(loss)),'Nonfinite joint loss'
        loss.backward();processed+=len(inputs['turn'])
    assert processed==expected
    for key in ['actor/pg_loss','actor/kl_loss']:
        if not metrics[key]:metrics[key]=[0.]
    # Fail closed rather than silently count a skipped optimizer step as training.
    norm=self.actor_module.clip_grad_norm_(self.config.max_grad_norm)if hasattr(self.actor_module,'clip_grad_norm_')else torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(),self.config.max_grad_norm)
    if not bool(torch.isfinite(norm)):
        self.actor_optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError('Nonfinite joint gradient; no optimizer update committed')
    self.actor_optimizer.step();self.actor_optimizer.zero_grad(set_to_none=True)
    metrics.update({'actor/grad_norm':[float(norm)],'actor/optimizer_updates':[1],
                    'actor/local_physical_rows':[processed],'actor/original_only':[1],
                    'actor/update_micro_batch_per_device':[micro_batch],
                    'actor/weighted_root_pg':[weighted_pg],'actor/weighted_root_kl':[weighted_kl]})
    if correction:
        metrics.update({'actor/weighted_return_nll':[weighted_return],
            'actor/weighted_return_loss':[data.meta_info['correction_eta']*weighted_return],
            'actor/local_original_return_rows':[return_rows],
            'actor/correction_eta':[data.meta_info['correction_eta']]})
    return metrics
