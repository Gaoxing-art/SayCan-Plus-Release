"""Verified correction targets on complete original TRAIN windows only."""
import copy
import json

from core.grpo.native.common import canonical
from core.grpo.native.protocol import branch, gt_ids, validate_row


def window_targets(row, attempts, expected_source_sha256, intervention_allowed=True):
    bundle, _, _ = validate_row(row)
    assert 1 <= len(row['images']) <= 32
    gt = set(gt_ids(bundle))
    assert gt and len(gt) < len(row['images'])
    source_sha = canonical({'prompt': row['prompt'], 'images': row['images']})
    assert source_sha == expected_source_sha256, 'View differs from the immutable original TRAIN window'
    by_frame = {}
    events = []
    for a in attempts:
        first = a['first_frame_id']
        event = dict(root_index=a['root_index'], first_frame_id=first)
        if first in gt:
            event['status'] = 'CORRECT_FIRST_NO_RETURN'
        elif not intervention_allowed:
            event['status'] = 'BLOCKED_NO_RETURN'
        else:
            decision = branch(row, first)
            if not decision['second_valid'] or not a['second_valid']:
                event['status'] = 'NO_ELIGIBLE_CHILD'
            else:
                second = a.get('second_frame_id')
                legal = {f['sample_id'] for f in json.loads(decision['child_row']['answer'])['manifest']['frames']}
                hit = int(second in legal and second in gt)
                assert a['second_reward'] == hit, 'Claimed child reward differs from original training GT'
                if not hit:
                    event['status'] = 'CHILD_NOT_CORRECT'
                else:
                    event.update(status='VERIFIED_RETURN', corrected_frame_id=second)
                    by_frame.setdefault(second, []).append(a['root_index'])
        events.append(event)
    count = len(by_frame)
    targets = [dict(record_id=row['record_id'], frame_id=fid, row=copy.deepcopy(row),
                    root_indices=roots, weight=1. / count, source_view_sha256=source_sha,
                    provenance='TRAIN_GT_verified_child_to_original_window')
               for fid, roots in sorted(by_frame.items())]
    assert not targets or abs(sum(t['weight'] for t in targets) - 1.) < 1e-12
    return targets, events
