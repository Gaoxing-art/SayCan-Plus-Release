"""C-owned EasyR1 Qwen3-VL head projection, without changing its backbone.

Install before model initialization. EasyR1 imports its forward by name when it
installs the multimodal/packing patch, so update both the definition and any
previously imported aliases. This also supports the existing initialized class.
"""
from __future__ import annotations

import sys


def make_forward(output_type):
    def projected_forward(self, input_ids, labels=None, logits_to_keep=0, **kwargs):
        outputs = self.model(input_ids=input_ids, **kwargs)
        hidden_states = outputs[0]
        index = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, index, :])
        return output_type(logits=logits)

    projected_forward._vig_response_head_projection = True
    return projected_forward


def install():
    from verl.models.transformers import qwen3_vl as vendor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    old = vendor.qwen3_vl_model_forward
    if getattr(old, '_vig_response_head_projection', False):
        projected = old
    else:
        projected = make_forward(vendor.Qwen3VLCausalLMOutputWithPast)
    aliases = []
    for name, module in list(sys.modules.items()):
        if name == 'verl' or name.startswith('verl.'):
            namespace = vars(module) if module is not None else {}
            if namespace.get('qwen3_vl_model_forward') is old:
                namespace['qwen3_vl_model_forward'] = projected
                aliases.append(name)
    vendor.qwen3_vl_model_forward = projected
    Qwen3VLForConditionalGeneration.forward = projected
    assert vendor.qwen3_vl_model_forward is Qwen3VLForConditionalGeneration.forward
    return {'status': 'PASS', 'updated_alias_modules': aliases,
            'EasyR1_multimodal_backbone_unchanged': True,
            'conditional_forward_supports_response_indices': True,
            'method': 'same_HF_logits_to_keep_after_vendor_backbone'}
