"""Task-owned hooks; keep pinned vendor files and unrelated running jobs untouched."""
import functools
import os
_installed=False


def install():
    global _installed
    if _installed:return
    import torch
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from verl.workers.rollout.vllm_rollout_spmd import vLLMRollout
    import verl.workers.rollout.vllm_rollout_spmd as rollout_module
    original_llm=rollout_module.LLM
    def fresh_view_engine(*args,**kwargs):
        kwargs['enable_prefix_caching']=False
        return original_llm(*args,**kwargs)
    rollout_module.LLM=fresh_view_engine
    from core.grpo.native.joint_actor import update_policy
    DataParallelPPOActor.update_policy=update_policy
    # Wrap the custom update with existing LoRA/optimizer/frozen-reference audits.
    from core.grpo.native import runtime_init
    runtime_init.install()
    from verl.workers.fsdp_workers import FSDPWorker
    from core.grpo.native.view_cache import invalidate_new_views
    old_process=FSDPWorker._process_multi_modal_inputs
    @functools.wraps(old_process)
    def process(self,data):
        # K varies per update. Native elementwise uid comparison cannot handle
        # different batch lengths and must never retain a previous full view.
        if 'uid'in data.non_tensor_batch:invalidate_new_views(self._cache,data.non_tensor_batch['uid'])
        return old_process(self,data)
    FSDPWorker._process_multi_modal_inputs=process
    old_generate=vLLMRollout.generate_sequences
    @functools.wraps(old_generate)
    def generate(self,prompts):
        from core.grpo.native.thinking_budget import take_policy_masks,set_prompt_seeds
        assert self.config.thinking_token_cap==1024 and self.config.response_length==1536
        seeds=prompts.non_tensor_batch.get('sampling_seed')
        set_prompt_seeds(None if seeds is None else list(seeds))
        try:out=old_generate(self,prompts)
        finally:set_prompt_seeds(None)
        masks=take_policy_masks();dense=out.batch['response_mask'];action=torch.zeros_like(dense)
        assert len(masks)==len(out)
        for i,m in enumerate(masks):
            length=int(dense[i].sum());assert length==len(m) and set(m)<={0,1} and m.count(0)<=1
            action[i,:length]=torch.tensor(m,device=action.device,dtype=action.dtype)
        out.batch['policy_action_mask']=action
        return out
    vLLMRollout.generate_sequences=generate
    if os.environ.get('VIG_FRAME_RUN_MANIFEST'):
        from core.grpo.native import trainer, checkpoint_hooks
        trainer.install();checkpoint_hooks.install()
    _installed=True
