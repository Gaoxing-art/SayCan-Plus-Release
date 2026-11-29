"""Read-only, exact SFT adapter loading shared by actor, reference and audit.

No merging, dtype downcast of the saved adapter, or adapter disabling. The
LoRA leaf class only isolates FP32 matrices from the parent's BF16 FSDP policy;
it inherits nn.Linear.forward unchanged and does not reinitialize parameters.
"""
import hashlib
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

from core.grpo.native import common
from core.grpo.preparation import valid_lora_targets
BASE, ADAPTER, ADAPTER_SHA = Path(common._manifest['base_model']), common.ACTOR, common.ACTOR_SHA


class SFTLoRALinear(torch.nn.Linear):
    """Exact original Linear computation, isolated FSDP mixed precision."""


def adapter_digest(path=None):
    path = ADAPTER if path is None else path
    h = hashlib.sha256()
    with (Path(path) / 'adapter_model.safetensors').open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def assert_sft_tensors(model, adapter_path=None):
    adapter_path = ADAPTER if adapter_path is None else adapter_path
    saved = load_file(str(Path(adapter_path) / 'adapter_model.safetensors'), device='cpu')
    actual = get_peft_model_state_dict(model, adapter_name='default')
    assert set(saved) == set(actual), 'SFT tensor names changed'
    for name in saved:
        assert 'language_model.layers.' in name and '.lora_' in name, name
        assert actual[name].dtype == saved[name].dtype, (name, actual[name].dtype, saved[name].dtype)
        assert torch.equal(actual[name].detach().cpu(), saved[name]), f'SFT tensor mismatch: {name}'
    return {'tensor_count': len(saved), 'parameter_count': sum(x.numel() for x in saved.values()),
            'saved_dtypes': sorted({str(x.dtype) for x in saved.values()}), 'all_saved_tensors_exact': True}


def load_sft_adapter(base, adapter_path, trainable):
    adapter_path = Path(adapter_path)
    assert adapter_path.resolve() == ADAPTER.resolve(), 'Expected the matched completed current-run Frame SFT2'
    assert adapter_digest(adapter_path) == ADAPTER_SHA, 'Current-run SFT adapter hash changed'
    model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=trainable,
                                     autocast_adapter_dtype=True, local_files_only=True)
    config = model.peft_config['default']
    assert config.r == 16 and config.lora_alpha == 32 and config.lora_dropout == 0
    assert valid_lora_targets(config.target_modules, base.config.text_config.num_hidden_layers)
    assert len(model.peft_config) == 1 and model.active_adapter == 'default'
    identity = assert_sft_tensors(model, adapter_path)
    for name, module in model.named_modules():
        if ('.lora_A.' in name or '.lora_B.' in name) and isinstance(module, torch.nn.Linear):
            module.__class__ = SFTLoRALinear  # no allocation, mutation of weights or new forward
    if not trainable:
        model.requires_grad_(False)
    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    assert all('.lora_' in name and 'language_model.layers.' in name for name in trainable_names)
    assert bool(trainable_names) == trainable
    model.eval()
    model._vig_sft_initial_identity = {**identity, 'adapter_path': str(adapter_path),
                                     'adapter_sha256': ADAPTER_SHA, 'trainable': trainable,
                                     'adapter_active': True, 'trainable_names': trainable_names}
    return model
