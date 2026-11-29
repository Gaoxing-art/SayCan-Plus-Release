"""Observe native saves and exercise the original distributed loader."""
import functools,os,time
from pathlib import Path
from core.grpo.native.common import *
_installed=False

def normalized_batch(actor_config,manifest,world_size=None):
    world_size = manifest['world_size'] if world_size is None else world_size
    total=manifest['response_batch']
    assert total==manifest['original_root_denominator']==8*manifest['group_size']
    assert total%world_size==0 and actor_config.global_batch_size==total
    assert actor_config.global_batch_size_per_device==total//world_size
    return total,total//world_size

def install():
    global _installed
    if _installed:return
    manifest=read(os.environ['VIG_FRAME_RUN_MANIFEST']);report=Path(manifest['report_dir'])
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from verl.utils.fsdp_utils import load_fsdp_model,offload_fsdp_model,offload_fsdp_optimizer
    from verl.workers.fsdp_workers import FSDPWorker
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
    from verl.trainer.ray_trainer import RayPPOTrainer
    from core.grpo.native.preflight_fingerprints import model_fingerprints,summarize
    from core.grpo.native.state_fingerprint import signature
    from safetensors.torch import load_file
    identities={};updates=manifest['start_step']
    def fingerprint(module,offloaded=False):
        if offloaded:load_fsdp_model(module)
        try:
            with FSDP.summon_full_params(module,writeback=False,rank0_only=False):return model_fingerprints(module)
        finally:
            if offloaded:offload_fsdp_model(module)
    old_build=FSDPWorker._build_model_optimizer
    @functools.wraps(old_build)
    def build(self,*args,**kwargs):
        result=old_build(self,*args,**kwargs);role=kwargs.get('role',args[-1] if args else None)
        if role in ('actor','ref'):
            total,per_rank=normalized_batch(self.config.actor,manifest)
            module=self.fsdp_module if role=='actor' else self.ref_fsdp_module
            offloaded=self._use_param_offload if role=='actor' else self._use_ref_param_offload
            initial=fingerprint(module,offloaded)
            assert initial['adapter']==summarize(load_file(str(ACTOR/'adapter_model.safetensors'),device='cpu'))
            if role=='ref':assert not any(p.requires_grad for p in module.parameters())
            identities[role]=(module,offloaded,initial)
            atomic(report/f'identity_{role}_rank{self.rank}.json',{'status':'PASS','initial_adapter_sha256':ACTOR_SHA,
                'global_response_batch':total,'per_GPU_responses':per_rank,'reference_frozen':role=='ref','fingerprint':initial})
        return result
    FSDPWorker._build_model_optimizer=build
    old_update=DataParallelPPOActor.update_policy
    @functools.wraps(old_update)
    def update(self,data):
        nonlocal updates
        result=old_update(self,data);updates+=1
        assert manifest['start_step']<updates<=manifest['max_steps']
        return result
    DataParallelPPOActor.update_policy=update
    native_save=FSDPCheckpointManager.save_checkpoint;native_load=FSDPCheckpointManager.load_checkpoint
    @functools.wraps(native_save)
    def save(self,path,save_model_only=False):
        path=Path(path);cp=path.parent;step=int(cp.name.removeprefix('global_step_'))
        assert step==updates and manifest['start_step']<step<=manifest['max_steps'] and not save_model_only
        assert cp.parent==Path(manifest['output_dir']) and self.model is identities['actor'][0]
        initial=identities['actor'][2];before=fingerprint(self.model)
        assert before['vision_projector']==initial['vision_projector']
        ref,offloaded,ref_initial=identities['ref']
        assert fingerprint(ref,offloaded)==ref_initial and not any(p.requires_grad for p in ref.parameters())
        optimizer_before=signature(self.optimizer.state_dict());scheduler_before=signature(self.lr_scheduler.state_dict())
        optimizer_cpu=all(v.device.type=='cpu' for state in self.optimizer.state.values() for v in state.values() if isinstance(v,torch.Tensor))
        result=native_save(self,str(path),False)
        saved=load_file(str(path/'lora_adapter/adapter_model.safetensors'),device='cpu')
        assert summarize(saved)==before['adapter']
        rank=torch.distributed.get_rank();extra=path/f'extra_state_world_size_{WORLD_SIZE}_rank_{rank}.pt'
        extra= torch.load(extra,map_location='cpu',weights_only=False)
        assert signature(extra['lr_scheduler'])==scheduler_before and extra['rng']
        native_load(self,str(path))
        if optimizer_cpu:offload_fsdp_optimizer(self.optimizer)
        assert fingerprint(self.model)==before
        assert signature(self.optimizer.state_dict())==optimizer_before
        assert signature(self.lr_scheduler.state_dict())==scheduler_before
        assert signature(self.get_rng_state())==signature(extra['rng'])
        hashes={f'actor/{stem}_world_size_{WORLD_SIZE}_rank_{rank}.pt':sha(path/f'{stem}_world_size_{WORLD_SIZE}_rank_{rank}.pt') for stem in ('model','optim','extra_state')}
        atomic(report/f'checkpoint_step{step}_rank{rank}.json',{'status':'PASS','step':step,
            'native_model_optimizer_scheduler_RNG_reload_exact':True,'reference_unchanged':True,
            'vision_projector_unchanged':True,'actor_changed_from_initial':before['adapter']!=initial['adapter'],
            'actor_fingerprint':before,'shard_sha256':hashes})
        return result
    FSDPCheckpointManager.save_checkpoint=save
    @functools.wraps(native_load)
    def resume(self,path=None):
        result=native_load(self,path)
        if path and manifest['resume_path'] and Path(path)==Path(manifest['resume_path'])/'actor':
            from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict,StateDictOptions
            rank=torch.distributed.get_rank();path=Path(path)
            saved=load_file(str(path/'lora_adapter/adapter_model.safetensors'),device='cpu')
            assert fingerprint(self.model)['adapter']==summarize(saved)
            actual=get_optimizer_state_dict(self.model,self.optimizer,options=StateDictOptions(cpu_offload=True))
            expected=torch.load(path/f'optim_world_size_{WORLD_SIZE}_rank_{rank}.pt',map_location='cpu',weights_only=False)
            assert signature(actual)==signature(expected)
            extra=torch.load(path/f'extra_state_world_size_{WORLD_SIZE}_rank_{rank}.pt',map_location='cpu',weights_only=False)
            assert signature(self.lr_scheduler.state_dict())==signature(extra['lr_scheduler'])
            assert signature(self.get_rng_state())==signature(extra['rng'])
            ref,offloaded,ref_initial=identities['ref'];assert fingerprint(ref,offloaded)==ref_initial
            atomic(report/f'resume_rank{rank}.json',{'status':'PASS','source':str(path),'reference_still_initial_Fsft2':True})
        return result
    FSDPCheckpointManager.load_checkpoint=resume
    old_checkpoint=RayPPOTrainer._save_checkpoint
    @functools.wraps(old_checkpoint)
    def checkpoint(self):
        result=old_checkpoint(self);cp=Path(self.config.trainer.save_checkpoint_path)/f'global_step_{self.global_step}'
        hashes={}
        for rank in range(WORLD_SIZE):
            r=read(report/f'checkpoint_step{self.global_step}_rank{rank}.json');assert r['status']=='PASS'
            hashes.update(r['shard_sha256'])
        atomic(cp/'TRAINING_STATE.json',self._ab_training_state)
        required=['TRAINING_STATE.json','dataloader.pt','actor/lora_adapter/adapter_model.safetensors','actor/lora_adapter/adapter_config.json']
        required.extend(f'actor/{stem}_world_size_{WORLD_SIZE}_rank_{rank}.pt' for rank in range(WORLD_SIZE) for stem in ('model','optim','extra_state'))
        for name in required:assert (cp/name).is_file() and (cp/name).stat().st_size>0
        assert torch.load(cp/'dataloader.pt',map_location='cpu',weights_only=False)
        for name in required:
            if name not in hashes:hashes[name]=sha(cp/name)
        freeze(cp/'COMMITTED.json',{'status':'PASS','stage':'frame_GRPO','step':self.global_step,
            'run_name':manifest['run_name'],'lr':manifest['lr'],'initial_adapter_sha256':ACTOR_SHA,
            'image_parent_sha256':manifest['frozen_image_adapter_sha256'],
            'base_model_config_sha256':manifest['base_model_config_sha256'],
            'parent_data_version':manifest['parent_data_version'],
            'selection_receipt_sha256':manifest['selection_receipt_sha256'],
            'source_pool_sha256':manifest['source_pool_sha256'],
            'adapter_sha256':sha(cp/'actor/lora_adapter/adapter_model.safetensors'),
            'native_save_reload_passed_all_ranks':True,'world_size':WORLD_SIZE,'dataloader_rng_saved':True,
            'file_sha256':hashes,'group_size':manifest['group_size'],'prompt_batch':8,
            'response_batch':manifest['response_batch'],'credit_rule':manifest['credit_rule'],
            'optimize_original_only':True,'second_policy_rows':0,
            'code_lock':manifest['code_lock'],'train_sha256':manifest['train_sha256'],
            'protocol_sha256':manifest['protocol_sha256'],'variant':manifest['variant'],
            'aux_weight':manifest['aux_weight'],'seed':manifest['seed']})
        return result
    RayPPOTrainer._save_checkpoint=checkpoint
    old_restore=RayPPOTrainer._load_checkpoint
    @functools.wraps(old_restore)
    def restore(self):
        result=old_restore(self)
        if manifest['resume_path']:
            from core.grpo.native.state_fingerprint import signature
            saved=torch.load(Path(manifest['resume_path'])/'dataloader.pt',map_location='cpu',weights_only=False)
            assert signature(self.train_dataloader.state_dict())==signature(saved)
            assert self.global_step==manifest['start_step']
            atomic(report/'dataloader_resume.json',{'status':'PASS','step':self.global_step,'state_exact':True})
        return result
    RayPPOTrainer._load_checkpoint=restore
    _installed=True
