"""Attach verified answer targets to original-window tensors, never child tensors."""
import copy

import numpy as np
import torch

from core.grpo.native.common import canonical
from core.grpo.native.correction_targets import window_targets
from core.grpo.native.correction_tensors import template_tokens, teacher_fields


def attach(trainer, first, ledger, original_rows, window_uids, group_size):
    from verl.protocol import DataProto
    assert group_size in (4,8) and len(first) == 8*group_size and len(ledger) == 8*group_size
    first.batch['correction_weight'] = torch.zeros_like(first.batch['loss_weight'])
    teachers, audit = [], []
    for j in range(8):
        begin = j * group_size
        rid = str(first.non_tensor_batch['record_id'][begin])
        original = original_rows[rid]
        digest = canonical({'prompt': original['prompt'], 'images': original['images']})
        attempts = ledger[begin:begin+group_size]
        assert all(a['record_id'] == rid for a in attempts)
        # A blocked intervention has no observed child and cannot create a target.
        targets, events = window_targets(original, attempts, digest)
        audit.append(dict(record_id=rid, source_view_sha256=digest, window_index=j,
            targets=[{k:v for k,v in t.items() if k!='row'} for t in targets], events=events))
        for target in targets:
            teacher = copy.deepcopy(first[begin:begin+1])
            assert list(teacher.non_tensor_batch['multi_modal_data'][0]['images']) == original['images']
            spec = template_tokens(trainer.tokenizer, target['frame_id'])
            n = len(spec['generation_suffix'])
            assert teacher.batch['prompts'][0, -n:].tolist() == spec['generation_suffix']
            fields = teacher_fields(teacher.batch, spec['context_suffix'], spec['answer_ids'],
                                    spec['trim_prompt_tokens'], trainer.tokenizer.pad_token_id)
            for key, value in fields.items():
                teacher.batch[key] = value
            teacher.batch['turn'].fill_(2)
            teacher.batch['loss_weight'].zero_()
            teacher.batch['correction_weight'].fill_(target['weight'])
            for key in ['accuracy_advantage','verification_credit','turn_advantage']:
                teacher.batch[key].zero_()
            teacher.non_tensor_batch['uid'] = np.array([canonical(['original_return', window_uids[j], digest])], dtype=object)
            # Native generation consumes raw_prompt_ids. Teacher forcing uses
            # the audited expanded prompt tensors directly, with original
            # image paths; no rollout-only fields need to be reconstructed.
            teachers.append(teacher)
    return DataProto.concat([first, *teachers]) if teachers else first, audit
