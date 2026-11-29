"""Answer-only teacher forcing using original images and the SFT2 context."""
import json
import re

import torch

GENERATION_SUFFIX = '<|im_start|>assistant\n<think>\n'
EMPTY_THINKING_CONTEXT = '<|im_start|>assistant\n<think>\n\n</think>\n\n'


def template_tokens(tokenizer, frame_id):
    """Derive the exact BPE boundary; two newline tokens need not equal '\n\n'."""
    assert isinstance(frame_id, str) and re.fullmatch(r'F\d{3}', frame_id)
    generated = tokenizer.encode(GENERATION_SUFFIX, add_special_tokens=False)
    empty = tokenizer.encode(EMPTY_THINKING_CONTEXT, add_special_tokens=False)
    shared = 0
    while shared < min(len(generated), len(empty)) and generated[shared] == empty[shared]:
        shared += 1
    assert shared > 0
    answer = json.dumps({'frame_id': frame_id}, separators=(',', ':')) + '<|im_end|>\n'
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    assert tokenizer.decode(answer_ids, skip_special_tokens=False) == answer
    return dict(generation_suffix=generated, trim_prompt_tokens=len(generated)-shared,
                context_suffix=empty[shared:], answer_ids=answer_ids)


def teacher_fields(original, context_suffix, answer_ids, trim_prompt_tokens, pad_id):
    """One left-padded native root -> one original-view teacher response.

    Only the generation suffix's tokenization boundary changes to reproduce the
    saved SFT2 empty-thinking context. Original image tokens and their positions
    are copied exactly. No child tensors or sampled rationale are accepted.
    """
    prompt = original['prompts']
    assert prompt.ndim == 2 and len(prompt) == 1
    pwidth = prompt.shape[-1]
    response_width = original['responses'].shape[-1]
    mask = original['attention_mask'][:, :pwidth].bool()
    valid = mask[0].nonzero(as_tuple=False).flatten()
    assert len(valid) > trim_prompt_tokens >= 0
    assert valid.tolist() == list(range(int(valid[0]), pwidth)), 'Expected a contiguous left-padded original prompt'
    assert original['position_ids'].ndim == 3 and original['position_ids'].shape[0] == 1
    keep = len(valid) - trim_prompt_tokens
    source = valid[:keep]
    new_prompt = torch.full_like(prompt, pad_id)
    new_prompt[0, -keep:] = prompt[0, source]
    prompt_mask = torch.zeros_like(original['attention_mask'][:, :pwidth])
    prompt_mask[0, -keep:] = 1
    old_positions = original['position_ids'][:, :, :pwidth]
    prompt_positions = torch.zeros_like(old_positions)
    prompt_positions[0, :, -keep:] = old_positions[0, :, source]
    context_suffix, answer_ids = list(context_suffix), list(answer_ids)
    assert answer_ids and len(context_suffix) + len(answer_ids) <= response_width
    response = torch.full_like(original['responses'], pad_id)
    tokens = context_suffix + answer_ids
    response[0, :len(tokens)] = torch.as_tensor(tokens, dtype=response.dtype, device=response.device)
    response_mask = torch.zeros_like(original['response_mask'])
    response_mask[0, :len(tokens)] = 1
    action_mask = torch.zeros_like(response_mask)
    action_mask[0, len(context_suffix):len(tokens)] = 1
    delta = torch.arange(1, response_width + 1, device=old_positions.device, dtype=old_positions.dtype)
    response_positions = prompt_positions[:, :, -1:] + delta[None, None, :]
    return dict(prompts=new_prompt, responses=response,
                input_ids=torch.cat([new_prompt, response], dim=-1),
                attention_mask=torch.cat([prompt_mask, response_mask], dim=-1),
                response_mask=response_mask, policy_action_mask=action_mask,
                position_ids=torch.cat([prompt_positions, response_positions], dim=-1))
