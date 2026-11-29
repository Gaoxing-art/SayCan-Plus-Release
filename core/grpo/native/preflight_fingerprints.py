"""Parameter-only, read-only fingerprints shared by FSDP and fresh HF reload."""
import hashlib
import json


def normalized(name):
    return name.replace('_fsdp_wrapped_module.', '').replace('.default.', '.')


def tensor_info(tensor):
    value = tensor.detach().cpu().contiguous()
    return {'shape': list(value.shape), 'dtype': str(value.dtype),
            'sha256': hashlib.sha256(value.view(__import__('torch').uint8).numpy().tobytes()).hexdigest()}


def summarize(tensors):
    entries = {normalized(name): tensor_info(value) for name, value in sorted(tensors.items())}
    return {'tensor_count': len(entries), 'tensors': entries,
            'sha256': hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}


def model_fingerprints(model):
    adapter = {}
    vision = {}
    for name, value in model.named_parameters():
        name = normalized(name)
        if '.lora_' in name:
            assert 'language_model.layers.' in name, name
            adapter[name] = value
        elif any(part in name for part in ('visual', 'vision', 'merger', 'projector')):
            assert not value.requires_grad, name
            vision[name] = value
    assert adapter and vision
    return {'adapter': summarize(adapter), 'vision_projector': summarize(vision)}
