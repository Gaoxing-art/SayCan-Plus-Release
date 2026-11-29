"""Exact response-position likelihoods without prompt-wide vocabulary logits."""
import json
import os
from pathlib import Path
import time


def prediction_indices(indices, sequence_length, response_length):
    import torch
    columns = indices.remainder(sequence_length)
    keep = (columns >= sequence_length - response_length - 1) & (columns < sequence_length - 1)
    return torch.nonzero(keep, as_tuple=False).flatten()


def forward(actor, micro_batch, temperature):
    import torch
    from verl.workers.actor import dp_actor as native
    assert actor.config.padding_free and actor.config.ulysses_size == 1
    input_ids = micro_batch['input_ids']
    batch_size, seqlen = input_ids.shape
    mask = micro_batch['attention_mask']
    positions = micro_batch['position_ids']
    response_length = micro_batch['responses'].size(-1)
    if positions.dim() == 3:
        positions = positions.transpose(0, 1)
    mm = native.batch_collate(micro_batch['multi_modal_inputs']) if 'multi_modal_inputs' in micro_batch else {}
    mm = {key: torch.cat(values, dim=0) for key, values in mm.items()}
    packed, indices, *_ = native.unpad_input(input_ids.unsqueeze(-1), mask)
    packed = packed.transpose(0, 1)
    if positions.dim() == 3:
        packed_positions = native.index_first_axis(
            native.rearrange(positions, 'c b s ... -> (b s) c ...'), indices).transpose(0, 1).unsqueeze(1)
    else:
        packed_positions = native.index_first_axis(
            native.rearrange(positions.unsqueeze(-1), 'b s ... -> (b s) ...'), indices).transpose(0, 1)
    keep = prediction_indices(indices, seqlen, response_length)
    assert keep.numel() > 0
    labels = torch.roll(packed, shifts=-1, dims=1).squeeze(0).index_select(0, keep)
    output = actor.actor_module(input_ids=packed, attention_mask=None, position_ids=packed_positions,
                                **mm, use_cache=False, logits_to_keep=keep)
    logits = output.logits.squeeze(0)
    assert logits.shape[0] == len(keep)
    logits.div_(temperature)
    selected = actor.log_probs_from_logits(logits=logits, labels=labels)
    scattered = selected.new_zeros(packed.numel()).scatter(0, keep, selected)
    dense = native.pad_input(scattered.unsqueeze(-1), indices, batch=batch_size, seqlen=seqlen)
    result = dense.squeeze(-1)[:, -response_length - 1:-1]
    actor._response_logits_last = {'full_context_tokens': packed.numel(), 'projected_response_positions': len(keep),
                                   'vocabulary_projection_fraction': len(keep) / packed.numel(),
                                   'microbatch_rows': batch_size, 'response_width': response_length}
    return result


def install():
    import functools
    import torch
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    cls = DataParallelPPOActor
    if getattr(cls, '_response_logits_installed', False):
        return
    native_forward = cls._forward_micro_batch
    m = json.loads(Path(os.environ['VIG_FRAME_RUN_MANIFEST']).read_text())

    @functools.wraps(native_forward)
    def compute(self, micro_batch, temperature):
        value = forward(self, micro_batch, temperature)
        role = 'actor' if hasattr(self.config, 'optim') else 'reference'
        rank = torch.distributed.get_rank()
        path = Path(m['report_dir']) / f'RESPONSE_LOGITS_{role}_rank{rank}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(self._response_logits_last, status='PASS', observed_at=time.time(),
                                             full_context_preserved=True, response_logprob_width=value.shape[-1]), indent=2))
        temporary.replace(path)
        return value

    cls._forward_micro_batch = compute
    cls._response_logits_installed = True
