"""Thin bbox-only adapter around the immutable formal multi-GT evaluator."""
import json
import math
import re
import statistics


def bbox_only(raw, frame, baseline):
    value = json.loads(raw, object_pairs_hook=baseline.no_duplicate_keys,
                       parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if not isinstance(value, dict) or set(value) != {'prediction'}:
        raise ValueError('Exactly one prediction required')
    p = value['prediction']
    if p is None:
        return json.dumps(value)
    if not isinstance(p, dict) or set(p) != {'bbox'}:
        raise ValueError('SFT1 prediction must contain bbox only')
    b = p['bbox']
    if not isinstance(b, list) or len(b) != 4 or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1000 for x in b):
        raise ValueError('Invalid bbox')
    if not b[0] < b[2] or not b[1] < b[3]:
        raise ValueError('Degenerate bbox')
    # Known image identity is injected ONLY for scoring. The model never receives it.
    return json.dumps({'prediction': {'frame_id': frame['sample_id'], 'bbox': b}})


def score(row, raw, stage, baseline):
    out = {'formal_iou': 0.0, 'json_valid': False, 'illegal_frame_id': False, 'multiple_prediction': False,
           'valid_gt_frame': False, 'source_unreachable': row['unreachable_single_frame']}
    if row['unreachable_single_frame']:
        assert stage == 'sft1' and raw is None
        return out
    multiple = raw.count('"prediction"') > 1
    try:
        answer = bbox_only(raw, row['input_frame'], baseline) if stage == 'sft1' else raw
        pred, valid, error = baseline.parse_separate_prediction(answer, row['target_category'].title(), row['manifest'])
        ids = {f['sample_id'] for f in row['manifest']['frames']}
        illegal = any(f not in ids for f in re.findall(r'F\d{3}', answer))
        multiple |= error == 'multiple_valid_json_objects'
        out.update(json_valid=bool(valid), illegal_frame_id=illegal, multiple_prediction=multiple)
        if valid and not pred['is_null'] and not illegal and not multiple:
            out['formal_iou'] = float(baseline.best_gt_match(row['gt_slot'], pred)[0])
            out['valid_gt_frame'] = any(int(b['frame_idx']) == int(pred['original_frame_idx']) for t in row['gt_slot']['tracks'] for b in t['boxes'])
    except (ValueError, TypeError, KeyError, baseline.DuplicateKeyError):
        out['multiple_prediction'] = multiple
    return out


def aggregate(rows):
    evaluated = [r for r in rows if not r['source_unreachable']]
    frame_hits = [r for r in rows if r['valid_gt_frame']]
    miou = statistics.mean(r['formal_iou'] for r in rows) if rows else None
    return {'positive_slots': len(rows), 'actually_inferred_slots': len(evaluated),
            'unavailable_slots': len(rows) - len(evaluated),
            'Conditional_BBox_mIoU': statistics.mean(r['formal_iou'] for r in evaluated) if evaluated else None,
            'Positive_Micro_mIoU': miou,
            **{f'Pos@{t}': statistics.mean(r['formal_iou'] >= t for r in rows) if rows else None for t in (.3, .5, .7)},
            'JSON_valid': sum(r['json_valid'] for r in rows),
            'JSON_valid_rate_among_inferred': statistics.mean(r['json_valid'] for r in evaluated) if evaluated else None,
            'illegal_frame_id': sum(r['illegal_frame_id'] for r in rows), 'multiple_prediction': sum(r['multiple_prediction'] for r in rows),
            'valid_gt_frame_rate': len(frame_hits) / len(rows) if rows else None,
            'conditional_grounding_mIoU_on_valid_frames': statistics.mean(r['formal_iou'] for r in frame_hits) if frame_hits else None,
            'source_unreachable_kept_positive_zero': len(rows) - len(evaluated),
            'single_frame_reachable_only_mIoU': statistics.mean(r['formal_iou'] for r in evaluated) if evaluated else None,
            'answer_open_rate': statistics.mean(bool(r.get('answer_open')) for r in evaluated) if evaluated else None,
            'answer_close_rate': statistics.mean(bool(r.get('answer_close')) for r in evaluated) if evaluated else None,
            'answer_complete_rate': statistics.mean(bool(r.get('answer_complete')) for r in evaluated) if evaluated else None,
            'strict_format_rate': statistics.mean(bool(r.get('strict_format')) for r in evaluated) if evaluated else None,
            'natural_think_closure_rate': statistics.mean(bool(r.get('natural_think_close')) for r in evaluated) if evaluated else None,
            'thinking_tokens_mean': statistics.mean(r.get('thinking_tokens', 0) for r in evaluated) if evaluated else None,
            'thinking_tokens_median': statistics.median(r.get('thinking_tokens', 0) for r in evaluated) if evaluated else None}
