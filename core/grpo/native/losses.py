"""Original-window PG: binary GRPO plus stop-gradient signed verification."""
import math
import torch


@torch.no_grad()
def first_advantages(rewards,group_size=4,eps=1e-6):
    r=torch.as_tensor(rewards,dtype=torch.float32)
    assert type(group_size)is int and group_size in (4,8)
    assert r.ndim==1 and len(r)>0 and len(r)%group_size==0
    assert bool(((r==0)|(r==1)).all())
    groups=r.reshape(-1,group_size)
    # Match the pinned native GRPO estimator: sample standard deviation.
    a=(groups-groups.mean(-1,keepdim=True))/(groups.std(-1,keepdim=True)+eps)
    return a.reshape(-1)


@torch.no_grad()
def verification_advantages(first,second,eligibility,group_size=4,verification_weight=.5):
    assert type(verification_weight)in (int,float) and math.isfinite(verification_weight)
    assert 0<=verification_weight<=1
    base=first_advantages(first,group_size)
    assert len(second)==len(eligibility)==len(base)
    credit=[]
    for c,z,eligible in zip(torch.as_tensor(first).tolist(),second,eligibility):
        assert type(eligible)is bool
        if eligible:
            assert type(z)in (int,float) and z in (0,1),'Eligible verification needs a binary observed result'
            credit.append((2*c-1)*z)
        else:
            assert z is None,'No-child branches must remain None, not synthetic zero'
            credit.append(0)
    verification=torch.tensor(credit,dtype=base.dtype,device=base.device)
    # Never center or normalize after this addition: all-wrong recovery must
    # suppress the original wrong action, not reward it relative to other errors.
    final=base+verification_weight*verification
    assert bool(torch.isfinite(final).all())
    return base,verification,final


def sequence_terms(logp,old_logp,ref_logp,advantage,action_mask,beta=.01,clip=.2):
    """Return one scalar per response. No cross-view or cross-turn whitening."""
    assert logp.shape==old_logp.shape==ref_logp.shape==action_mask.shape
    assert advantage.ndim==1 and len(advantage)==len(logp)
    count=action_mask.sum(-1);assert bool((count>0).all())
    # The old policy, reference, advantages and masks are observations.
    ratio=torch.exp(logp-old_logp.detach())
    a=advantage.detach()[:,None]
    pg=-torch.minimum(ratio*a,ratio.clamp(1-clip,1+clip)*a)
    d=ref_logp.detach()-logp
    kl=torch.exp(d)-d-1
    pg_seq=(pg*action_mask).sum(-1)/count
    kl_seq=(kl*action_mask).sum(-1)/count
    return pg_seq+beta*kl_seq,pg_seq,kl_seq


def local_loss(logp,old,ref,adv,mask,weights,root_denominator,world_size=1,beta=.01,clip=.2):
    assert type(root_denominator)is int and root_denominator>0
    assert type(world_size)is int and world_size>0
    terms,pg,kl=sequence_terms(logp,old,ref,adv,mask,beta,clip)
    assert weights.shape==terms.shape and bool((weights>=0).all())
    # Distributed gradients are averaged; compensate to recover the global sum.
    loss=(terms*weights.detach()).sum()*world_size/root_denominator
    return loss,pg,kl

