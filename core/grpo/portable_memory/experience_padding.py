"""Pad variable C inference rows to the user-selected microbatch, then trim."""
import functools
import json
import os
from pathlib import Path
import time


def padded_call(native, actor, data):
    from verl.protocol import DataProto
    micro = actor.config.micro_batch_size_per_device_for_experience
    assert micro >= 2
    n = len(data)
    pad = (-n) % micro
    if pad:
        extra = data[-1:].repeat(pad, interleave=True).to(data.batch['input_ids'].device)
        padded = DataProto.concat([data, extra])
    else:
        padded = data
    output = native(actor, padded)[:n]
    assert output.shape[0] == n
    return output, pad


def install():
    import torch
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    cls = DataParallelPPOActor
    if getattr(cls, '_c_experience_padding_installed', False):
        return
    m = json.loads(Path(os.environ['VIG_FRAME_RUN_MANIFEST']).read_text())
    assert m['variant'] in ('A', 'C')
    native = cls.compute_log_prob

    @functools.wraps(native)
    @torch.no_grad()
    def compute(self, data):
        output, pad = padded_call(native, self, data)
        rank = torch.distributed.get_rank()
        role = 'actor' if hasattr(self.config, 'optim') else 'reference'
        target = Path(m['report_dir']) / f'LOGPROB_BATCH_{role}_rank{rank}.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps({'status': 'PASS', 'microbatch': self.config.micro_batch_size_per_device_for_experience,
            'input_rows': len(data), 'inference_padding_rows': pad, 'returned_rows': len(output),
            'reward_or_optimizer_rows_added': 0, 'observed_at': time.time()}, indent=2))
        temporary.replace(target)
        return output

    cls.compute_log_prob = compute
    cls._c_experience_padding_installed = True
