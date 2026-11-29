"""Install run-scoped native GRPO hooks in driver and Ray worker processes."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

_installed = False


def bind():
    from core.grpo.preparation import verify_job
    path = Path(os.environ['VIG_FRAME_RUN_MANIFEST']).resolve()
    manifest = verify_job(path)
    vendor = Path(manifest['vendor'])
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from core.grpo.native import common
    common.configure(manifest)
    # The modified vendor has these two documented extension imports.
    from core.grpo.native import direct_sft_policy, thinking_budget
    for name, module in [('direct_sft_policy', direct_sft_policy), ('thinking_budget', thinking_budget)]:
        if name in sys.modules and sys.modules[name] is not module:
            raise ValueError('Conflicting GRPO vendor extension module: ' + name)
        sys.modules[name] = module
    return manifest


def install():
    global _installed
    if _installed:
        return
    manifest = bind()
    from core.grpo.native import joint_actor
    from core.grpo.portable_memory import c_padding, experience_padding, vendor_projection, response_logits
    if manifest['variant'] == 'C':
        joint_actor.update_policy = c_padding.wrap(joint_actor.update_policy)
    from core.grpo.native import frame_runtime
    frame_runtime.install()
    experience_padding.install()
    vendor_projection.install()
    response_logits.install()
    from core.grpo.native import trainer
    original = trainer.atomic
    history = {}

    def observe(path, value):
        path = Path(path)
        if path.parent == Path(manifest['report_dir']) / 'steps':
            step = value['step']
            row = dict(step=step, metrics=value['metrics'])
            if step in history and history[step] != row:
                raise ValueError('Conflicting step telemetry')
            history[step] = row
            if step % 10 == 0:
                ordered = [history[s] for s in sorted(history)]
                hits = sum(r['metrics']['first_hits'] for r in ordered)
                recent = ordered[-10:]
                print(json.dumps(dict(step=step, cumulative_original_reward=hits/(len(ordered)*32),
                    recent10_original_reward=sum(r['metrics']['first_hits'] for r in recent)/(len(recent)*32))), flush=True)
        return original(path, value)

    trainer.atomic = observe
    _installed = True
