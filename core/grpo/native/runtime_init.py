"""Existing image/LoRA/FSDP initialization audits, isolated from old reward hooks."""
import functools,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def write_report(name, obj):
    path = Path(os.environ.get('VIG_RUN_REPORT_DIR', str(ROOT / 'reports'))) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def install():
    import numpy as np
    import torch
    import verl.utils.dataset as dataset
    from verl.workers.fsdp_workers import FSDPWorker
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from verl.trainer import ray_trainer
    from core.grpo.native.direct_sft_policy import BASE, ADAPTER, ADAPTER_SHA
    from core.grpo.native import fp32_vllm_lora
    fp32_vllm_lora.install()
    reference_snapshots = {}
    from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager
    old_collect = FSDPVLLMShardingManager._collect_lora_weights

    @functools.wraps(old_collect)
    def collect(self):
        weights = old_collect(self)
        if os.environ.get('VIG_PREFLIGHT') == '1' and (not getattr(self, '_vig_initial_sync_audited', False)):
            from safetensors.torch import load_file
            expected = Path(os.environ.get('VIG_FRAME_RESUME_ADAPTER', str(ADAPTER)))
            saved = load_file(str(expected / 'adapter_model.safetensors'), device='cpu')
            actual = {n.replace('_fsdp_wrapped_module.', '').replace('.default.', '.'): p for n, p in weights.items()}
            assert set(actual) == set(saved), ('Rollout adapter transfer keys differ', set(actual) - set(saved), set(saved) - set(actual))
            assert all((actual[n].dtype == saved[n].dtype and torch.equal(actual[n], saved[n]) for n in saved)), 'Rollout received different initial LoRA weights'
            write_report(f'initial_rollout_adapter_sync_rank{torch.distributed.get_rank()}.json', {'original_epoch2_tensors_exact': True, 'tensor_count': len(saved), 'dtype': 'float32'})
            self._vig_initial_sync_audited = True
        return weights
    FSDPVLLMShardingManager._collect_lora_weights = collect

    def build_messages(self, example):
        messages = json.loads(example[self.prompt_key])
        assert [x['role'] for x in messages] == ['system', 'user']
        assert sum((x['type'] == 'image' for x in messages[1]['content'])) == len(example[self.image_key])
        return messages
    dataset.RLHFDataset._build_messages = build_messages
    old_init = dataset.RLHFDataset.__init__

    @functools.wraps(old_init)
    def dataset_init(self, *args, **kwargs):
        kwargs['truncation'] = 'error'
        old_init(self, *args, **kwargs)
    dataset.RLHFDataset.__init__ = dataset_init
    old_image = dataset.process_image

    def original_image(image, min_pixels, max_pixels):
        return old_image(image, None, None)
    dataset.process_image = original_image
    import verl.workers.rollout.vllm_rollout_spmd as rollout
    rollout.process_image = original_image
    import verl.utils.tokenizer as tokenizers
    old_processor = tokenizers.get_processor

    def get_processor(*args, **kwargs):
        processor = old_processor(*args, **kwargs)
        if processor is not None:
            processor.image_processor.min_pixels = 65536
            processor.image_processor.max_pixels = 262144
            if hasattr(processor.image_processor, 'size'):
                processor.image_processor.size = {'shortest_edge': 65536, 'longest_edge': 262144}
        return processor
    tokenizers.get_processor = get_processor
    import verl.workers.fsdp_workers as workers
    workers.get_processor = get_processor
    workers.process_image = original_image
    old_build = FSDPWorker._build_model_optimizer

    @functools.wraps(old_build)
    def build(self, *args, **kwargs):
        role = kwargs.get('role', args[-1] if args else None)
        torch.cuda.reset_peak_memory_stats()
        old_build(self, *args, **kwargs)
        if role in ('actor', 'ref'):
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from verl.utils.fsdp_utils import load_fsdp_model, offload_fsdp_model
            from safetensors.torch import load_file
            module = self.fsdp_module if role == 'actor' else self.ref_fsdp_module
            offloaded = self._use_param_offload if role == 'actor' else self._use_ref_param_offload
            if offloaded:
                load_fsdp_model(module)
            saved = load_file(str(ADAPTER / 'adapter_model.safetensors'), device='cpu')
            with FSDP.summon_full_params(module, writeback=False, rank0_only=False):
                trainable = [n for n, p in module.named_parameters() if p.requires_grad]
                forbidden = [n for n in trainable if any((x in n for x in ('visual', 'vision', 'merger', 'projector'))) or '.lora_' not in n]
                assert not forbidden and bool(trainable) == (role == 'actor'), forbidden
                actual = {n.replace('_fsdp_wrapped_module.', '').replace('.default.', '.'): p for n, p in module.named_parameters() if '.lora_' in n}
                assert set(actual) == set(saved), (set(actual) - set(saved), set(saved) - set(actual))
                assert all((actual[n].dtype == saved[n].dtype and torch.equal(actual[n].detach().cpu(), saved[n]) for n in saved))
                write_report(f'{role}_init_rank{self.rank}.json', {'initial_base': str(BASE), 'initial_adapter': str(ADAPTER), 'adapter_sha256': ADAPTER_SHA, 'saved_adapter_tensors_exact_after_fsdp': True, 'original_adapter_dtype_preserved': True, 'adapter_active': True, 'independent_frozen_reference': role == 'ref', 'trainable_names': trainable, 'vision_projector_frozen': True, 'normalized_update_responses': self.config.actor.global_batch_size, 'normalized_per_rank_responses': self.config.actor.global_batch_size_per_device, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
            if offloaded:
                offload_fsdp_model(module)
            if role == 'ref':
                assert self.ref_fsdp_module is not self.fsdp_module
                reference_snapshots[self.rank] = (module, {n: p.detach().cpu().clone() for n, p in module.named_parameters() if '.lora_' in n})
    FSDPWorker._build_model_optimizer = build
    old_update = DataParallelPPOActor.update_policy

    @functools.wraps(old_update)
    def update(self, data):
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        before = {n: p.detach().clone() for n, p in self.actor_module.named_parameters() if p.requires_grad}
        trainable_ids = {id(p) for p in self.actor_module.parameters() if p.requires_grad}
        optimizer_ids = {id(p) for group in self.actor_optimizer.param_groups for p in group['params']}
        assert trainable_ids == optimizer_ids, 'Optimizer must contain only the audited language LoRA'
        metrics = old_update(self, data)
        assert all((p.grad is None for p in self.actor_module.parameters() if not p.requires_grad))
        changed = [n for n, p in self.actor_module.named_parameters() if p.requires_grad and (not torch.equal(before[n], p.detach()))]
        rank = torch.distributed.get_rank()
        ref_module, ref_before = reference_snapshots[rank]
        assert not any((p.requires_grad for p in ref_module.parameters()))
        assert all((torch.equal(ref_before[n], p.detach().cpu()) for n, p in ref_module.named_parameters() if n in ref_before)), 'Frozen SFT reference changed'
        write_report(f'actor_update_rank{rank}.json', {'rank': rank, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'update_seconds': time.time() - started, 'changed_trainable_names': changed, 'all_changed_are_language_lora': all(('.lora_' in n and 'language_model' in n for n in changed)), 'reference_adapter_unchanged': True, 'metrics': {k: [float(x) for x in v] if isinstance(v, list) else float(v) for k, v in metrics.items()}})
        return metrics
    DataParallelPPOActor.update_policy = update
