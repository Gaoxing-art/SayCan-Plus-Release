"""Preserve the SFT adapter's FP32 computation in vLLM0.11 eager rollout.

The shipped Triton LoRA ops assert half/BF16 weights. This job-local fallback
uses torch F.linear for FP32 A/B only, matching PEFT's FP32 adapter plus a
single cast of the residual sum back to the BF16 base output. No model merge,
weight casting, reward, optimizer, or algorithm changes. Native half paths
remain intact. The run requires eager mode and no LoRA bias/embedding/head.
"""
import torch
import torch.nn.functional as F


@torch.inference_mode()
def fp32_shrink(wrapper, y, x, weights, scale):
    torch.backends.cuda.matmul.allow_tf32 = False
    x = x.reshape(-1, x.shape[-1]).float()
    indices = wrapper.token_lora_indices[:x.shape[0]]
    assert indices.numel() == x.shape[0] and y.dtype == torch.float32
    assert y.shape[0] == len(weights)
    for slice_index, stacked in enumerate(weights):
        assert stacked.dtype == torch.float32
        for slot in range(stacked.shape[0]):
            matrix = stacked[slot].reshape(-1, stacked.shape[-1])
            active = indices.eq(slot).to(torch.float32).unsqueeze(-1)
            contribution = F.linear(x, matrix) * float(scale) * active
            assert contribution.shape == y[slice_index].shape
            y[slice_index].add_(contribution)


@torch.inference_mode()
def fp32_expand(wrapper, y, x, weights, bias, output_slices, offset_start=0, add_inputs=True):
    assert bias is None, 'SFT epoch2 has no LoRA bias'
    assert x.ndim == 3 and x.dtype == torch.float32
    assert len(weights) == len(output_slices) == x.shape[0]
    flat = y.reshape(-1, y.shape[-1])
    indices = wrapper.token_lora_indices[:flat.shape[0]]
    assert indices.numel() == flat.shape[0] == x.shape[1]
    offset = offset_start
    for slice_index, (stacked, width) in enumerate(zip(weights, output_slices)):
        assert stacked.dtype == torch.float32
        delta = torch.zeros((flat.shape[0], width), dtype=torch.float32, device=flat.device)
        for slot in range(stacked.shape[0]):
            matrix = stacked[slot].reshape(-1, stacked.shape[-1])[:width]
            assert matrix.shape[0] == width
            active = indices.eq(slot).to(torch.float32).unsqueeze(-1)
            delta.add_(F.linear(x[slice_index].float(), matrix) * active)
        destination = flat[:, offset:offset + width]
        if add_inputs:
            destination.copy_((destination.float() + delta).to(destination.dtype))
        else:
            active = (indices.ge(0) & indices.lt(stacked.shape[0])).unsqueeze(-1)
            destination.copy_(torch.where(active,delta,destination.float()).to(destination.dtype))
        offset += width


def install():
    from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU
    if getattr(PunicaWrapperGPU, '_vig_fp32_installed', False):
        return
    old_shrink, old_expand = PunicaWrapperGPU.add_shrink, PunicaWrapperGPU.add_expand

    def shrink(self, y, x, lora_a_stacked, scale, **kwargs):
        if lora_a_stacked[0].dtype == torch.float32:
            return fp32_shrink(self, y, x, lora_a_stacked, scale)
        return old_shrink(self, y, x, lora_a_stacked, scale, **kwargs)

    def expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices,
               offset_start=0, add_inputs=True, **kwargs):
        if lora_b_stacked[0].dtype == torch.float32:
            return fp32_expand(self, y, x, lora_b_stacked, lora_bias_stacked,
                               output_slices, offset_start, add_inputs)
        return old_expand(self, y, x, lora_b_stacked, lora_bias_stacked, output_slices,
                          offset_start=offset_start, add_inputs=add_inputs, **kwargs)
    PunicaWrapperGPU.add_shrink = shrink
    PunicaWrapperGPU.add_expand = expand
    PunicaWrapperGPU._vig_fp32_installed = True
