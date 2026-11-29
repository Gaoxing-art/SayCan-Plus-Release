"""Match the existing HF thinking budget, including deterministic termination.

This is a CPU-testable vLLM adapter, not installed into any running job. The
runtime must keep response_mask dense and use the returned policy_action_mask
ONLY for actor policy/KL loss. The forced token is context, not a sampled action.
"""
import copy

def generate_budget(engine,inputs,params,requests,close_id,cap=1024,total=1536,prompt_seeds=None):
    assert 0<cap<total and params.n>=1
    first=copy.deepcopy(params);first.max_tokens=cap
    first.stop_token_ids=list(dict.fromkeys(list(params.stop_token_ids or [])+[close_id]))
    first.detokenize=True;first.skip_special_tokens=False;first.include_stop_str_in_output=True
    if hasattr(first,'__post_init__'):first.__post_init__()
    first_params=first
    if prompt_seeds is not None:
        assert len(prompt_seeds)==len(inputs)
        first_params=[]
        for seed in prompt_seeds:
            p=copy.deepcopy(first);p.seed=int(seed)
            if hasattr(p,'__post_init__'):p.__post_init__()
            first_params.append(p)
    initial=engine.generate(prompts=inputs,sampling_params=first_params,lora_request=requests,use_tqdm=False)
    assert len(initial)==len(inputs)
    responses=[];action_masks=[];statistics=[];continuations=[];following=[];following_loras=[];indices=[]
    for prompt_index,completion in enumerate(initial):
        branches=sorted(completion.outputs,key=lambda x:x.index);assert len(branches)==params.n
        for branch in branches:
            ids=list(branch.token_ids);assert ids and len(ids)<=cap
            natural=close_id in ids
            if natural:assert ids[-1]==close_id,'First phase must stop at sampled close token'
            forced=not natural and len(ids)==cap and branch.finish_reason=='length'
            mask=[1]*len(ids)
            if forced:ids.append(close_id);mask.append(0)
            row={'prompt_index':prompt_index,'rollout_index':branch.index,'natural_think_close':natural,
                 'forced_think_close':forced,'forced_token_position':cap if forced else None,
                 'thinking_tokens':len(branch.token_ids)-(1 if natural else 0)}
            responses.append(ids);action_masks.append(mask);statistics.append(row)
            if natural or forced:
                continuation=dict(inputs[prompt_index]);continuation['prompt_token_ids']=list(inputs[prompt_index]['prompt_token_ids'])+ids
                continuations.append(continuation);p=copy.deepcopy(params);p.n=1;p.max_tokens=total-len(ids)
                assert p.max_tokens>=1
                origin_seed=prompt_seeds[prompt_index]if prompt_seeds is not None else p.seed
                if origin_seed is not None:p.seed=(int(origin_seed)+branch.index+1)%(2**31)
                if hasattr(p,'__post_init__'):p.__post_init__()
                following.append(p);indices.append(len(responses)-1)
                if requests is not None:following_loras.append(requests[prompt_index])
    if continuations:
        outputs=engine.generate(prompts=continuations,sampling_params=following,
            lora_request=following_loras if requests is not None else None,use_tqdm=False)
        assert len(outputs)==len(indices)
        for i,completion in zip(indices,outputs):
            assert len(completion.outputs)==1
            ids=list(completion.outputs[0].token_ids);assert len(ids)<=total-len(responses[i])
            responses[i].extend(ids);action_masks[i].extend([1]*len(ids))
    for ids,mask,row in zip(responses,action_masks,statistics):
        assert len(ids)==len(mask)<=total
        assert mask.count(0)==int(row['forced_think_close'])
        row['response_tokens']=len(ids)
    assert len(responses)==len(inputs)*params.n
    return responses,action_masks,statistics
