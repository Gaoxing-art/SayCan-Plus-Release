"""Align C's FSDP forward/backward count across ranks using zero-weight rows.

Balancing variable root/teacher rows can otherwise leave different numbers of
microbatches on different ranks. Fixed per-turn counts avoid collective hangs;
the original losses, positive rows and global denominators are unchanged.
"""
import copy
import functools

import torch


def align_rows(data, maxima, micro=4):
    from verl.protocol import DataProto
    turns = data.batch['turn']
    counts = [int((turns != 2).sum()), int((turns == 2).sum())]
    needed = [int(maxima[i]) * micro - counts[i] for i in range(2)]
    assert min(needed) >= 0 and len(data) > 0
    pieces = [data]
    for kind, count in enumerate(needed):
        if not count:
            continue
        dummy = copy.deepcopy(data[:1]).repeat(count, interleave=True).to(turns.device)
        dummy.batch['turn'].fill_(0 if kind == 0 else 2)
        for key in ('loss_weight', 'correction_weight', 'turn_advantage', 'accuracy_advantage', 'verification_credit'):
            dummy.batch[key].zero_()
        pieces.append(dummy)
    result = DataProto.concat(pieces) if len(pieces) > 1 else data
    assert len(result) == sum(int(x) for x in maxima) * micro
    assert int((result.batch['turn'] != 2).sum()) == int(maxima[0]) * micro
    assert int((result.batch['turn'] == 2).sum()) == int(maxima[1]) * micro
    return result, sum(needed)


def wrap(native):
    @functools.wraps(native)
    def update(self, data):
        assert self.world_size in (4, 8) and data.meta_info['correction_denominator'] == 8
        micro = data.meta_info['update_micro_batch_per_device']
        turns = data.batch['turn']
        maxima = torch.tensor([(int((turns != 2).sum()) + micro - 1) // micro,
                               (int((turns == 2).sum()) + micro - 1) // micro],
                              device=turns.device, dtype=torch.int64)
        torch.distributed.all_reduce(maxima, op=torch.distributed.ReduceOp.MAX)
        aligned, padding = align_rows(data, maxima.tolist(), micro)
        metrics = native(self, aligned)
        metrics['actor/distributed_zero_weight_padding_rows'] = [padding]
        metrics['actor/synchronized_root_microbatches'] = [int(maxima[0])]
        metrics['actor/synchronized_return_microbatches'] = [int(maxima[1])]
        return metrics
    return update
