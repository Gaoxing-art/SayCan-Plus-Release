"""Full trusted-source/geometry/slot representative selection from raw inputs.

The selector computes each target
from the causal sampled boxes, annotation history, and track geometry.
"""
from __future__ import annotations
import hashlib
import json
import math
import statistics
from collections import defaultdict
from typing import Any


def ratio_factor(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return math.inf
    return max(a / b, b / a)

def median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")

def analyze_geometry(frame_rows: list[dict[str, Any]], width: int, height: int) -> None:
    """Attach geometry features and conservative suspicious flags in-place."""
    if not frame_rows:
        return
    image_area = float(width * height) if width > 0 and height > 0 else 0.0
    for row in frame_rows:
        x1, y1, x2, y2 = row["bbox"]
        w, h = x2 - x1, y2 - y1
        row["area_ratio"] = (w * h / image_area) if image_area > 0 and w > 0 and h > 0 else 0.0
        row["cx_norm"] = ((x1 + x2) / 2.0 / width) if width > 0 else float("nan")
        row["cy_norm"] = ((y1 + y2) / 2.0 / height) if height > 0 else float("nan")
        row["aspect_ratio"] = (w / h) if h > 0 else float("inf")
        hard: list[str] = []
        review: list[str] = []
        if w <= 0 or h <= 0:
            hard.append("degenerate_bbox")
        if width > 0 and height > 0 and (x1 < 0 or y1 < 0 or x2 > width or y2 > height):
            hard.append("out_of_bounds")
        if row["area_ratio"] < 0.00005:
            hard.append("near_zero_area")
        if row["area_ratio"] > 0.95:
            hard.append("near_full_image")
        row["hard_reasons"] = hard
        row["review_reasons"] = review

    valid_areas = [r["area_ratio"] for r in frame_rows if r["area_ratio"] > 0]
    valid_aspects = [r["aspect_ratio"] for r in frame_rows if math.isfinite(r["aspect_ratio"]) and r["aspect_ratio"] > 0]
    med_area, med_aspect = median(valid_areas), median(valid_aspects)
    for row in frame_rows:
        row["area_factor_vs_track_median"] = ratio_factor(row["area_ratio"], med_area)
        row["aspect_factor_vs_track_median"] = ratio_factor(row["aspect_ratio"], med_aspect)
        # Global extremes are review evidence.  They become exclusionary only
        # when both area and aspect are simultaneously extreme.
        if row["area_factor_vs_track_median"] > 12:
            row["review_reasons"].append("global_area_extreme")
        if row["aspect_factor_vs_track_median"] > 6:
            row["review_reasons"].append("global_aspect_extreme")
        if (row["area_factor_vs_track_median"] > 12 and
                row["aspect_factor_vs_track_median"] > 6):
            row["hard_reasons"].append("global_area_and_aspect_extreme")

    # Prefer isolated anomaly detection: neighbours agree, middle frame jumps.
    for index in range(1, len(frame_rows) - 1):
        prev, cur, nxt = frame_rows[index - 1], frame_rows[index], frame_rows[index + 1]
        ref_area = math.sqrt(max(prev["area_ratio"], 1e-12) * max(nxt["area_ratio"], 1e-12))
        if ratio_factor(prev["area_ratio"], nxt["area_ratio"]) <= 1.8 and ratio_factor(cur["area_ratio"], ref_area) > 4:
            cur["hard_reasons"].append("isolated_area_jump")
        ref_aspect = math.sqrt(max(prev["aspect_ratio"], 1e-12) * max(nxt["aspect_ratio"], 1e-12))
        if ratio_factor(prev["aspect_ratio"], nxt["aspect_ratio"]) <= 1.8 and ratio_factor(cur["aspect_ratio"], ref_aspect) > 3:
            cur["hard_reasons"].append("isolated_aspect_jump")
        neighbour_motion = math.hypot(prev["cx_norm"] - nxt["cx_norm"], prev["cy_norm"] - nxt["cy_norm"])
        expected_x = (prev["cx_norm"] + nxt["cx_norm"]) / 2.0
        expected_y = (prev["cy_norm"] + nxt["cy_norm"]) / 2.0
        residual = math.hypot(cur["cx_norm"] - expected_x, cur["cy_norm"] - expected_y)
        cur["center_residual_from_neighbour_midpoint"] = residual
        if neighbour_motion <= 0.15 and residual > 0.25:
            cur["hard_reasons"].append("isolated_center_jump")
    for index, row in enumerate(frame_rows):
        row.setdefault("center_residual_from_neighbour_midpoint", 0.0)
        row["hard_reasons"] = sorted(set(row["hard_reasons"]))
        row["review_reasons"] = sorted(set(row["review_reasons"]))
        row["suspicious"] = bool(row["hard_reasons"])
        # Robust typicality score; center position itself is intentionally not
        # rewarded.  Lower means closer to the track's stable geometry.
        area_dev = abs(math.log(max(row["area_ratio"], 1e-12) / max(med_area, 1e-12)))
        aspect_dev = abs(math.log(max(row["aspect_ratio"], 1e-12) / max(med_aspect, 1e-12)))
        row["canonical_quality_score"] = area_dev + 0.5 * aspect_dev + row["center_residual_from_neighbour_midpoint"]

def split_reasons(value: str) -> list[str]:
    return [item for item in str(value or "").split(";") if item]

def attach_strict_features(
    rows: list[dict[str, Any]],
    width: int,
    height: int,
    occluded_by_frame: dict[int, bool],
) -> None:
    rows.sort(key=lambda row: int(row["frame"]))
    for row in rows:
        bbox = json.loads(row["bbox"])
        x1, y1, x2, y2 = map(float, bbox)
        reasons = list(split_reasons(row["review_reasons"]))
        area = float(row["area_ratio"])
        area_factor = float(row["area_factor_vs_track_median"])
        aspect_factor = float(row["aspect_factor_vs_track_median"])
        if area < 0.0001:
            reasons.append("strict_tiny_area")
        if area > 0.90:
            reasons.append("strict_near_full_image")
        if area_factor > 8:
            reasons.append("strict_global_area_deviation")
        if aspect_factor > 4:
            reasons.append("strict_global_aspect_deviation")
        edge_count = sum((x1 <= 1e-3, y1 <= 1e-3, x2 >= width - 1e-3, y2 >= height - 1e-3))
        if edge_count >= 2:
            reasons.append("multiple_image_edges_touched")
        occluded = bool(occluded_by_frame.get(int(row["frame"]), False))
        if occluded:
            reasons.append("cvat_occluded")
        row["edge_touch_count"] = edge_count
        row["cvat_occluded"] = occluded
        row["strict_review_reasons"] = sorted(set(reasons))

    for index in range(1, len(rows) - 1):
        previous, current, following = rows[index - 1], rows[index], rows[index + 1]
        previous_area, current_area, following_area = (
            float(previous["area_ratio"]),
            float(current["area_ratio"]),
            float(following["area_ratio"]),
        )
        area_reference = math.sqrt(max(previous_area, 1e-12) * max(following_area, 1e-12))
        if ratio_factor(previous_area, following_area) <= 2.0 and ratio_factor(current_area, area_reference) > 3.0:
            current["strict_review_reasons"].append("strict_isolated_area_jump")

        previous_aspect, current_aspect, following_aspect = (
            float(previous["aspect_ratio"]),
            float(current["aspect_ratio"]),
            float(following["aspect_ratio"]),
        )
        aspect_reference = math.sqrt(max(previous_aspect, 1e-12) * max(following_aspect, 1e-12))
        if ratio_factor(previous_aspect, following_aspect) <= 2.0 and ratio_factor(current_aspect, aspect_reference) > 2.5:
            current["strict_review_reasons"].append("strict_isolated_aspect_jump")

        previous_x, previous_y = float(previous["cx_norm"]), float(previous["cy_norm"])
        current_x, current_y = float(current["cx_norm"]), float(current["cy_norm"])
        following_x, following_y = float(following["cx_norm"]), float(following["cy_norm"])
        neighbour_motion = math.hypot(previous_x - following_x, previous_y - following_y)
        residual = math.hypot(
            current_x - (previous_x + following_x) / 2.0,
            current_y - (previous_y + following_y) / 2.0,
        )
        if neighbour_motion <= 0.20 and residual > 0.20:
            current["strict_review_reasons"].append("strict_isolated_center_jump")

    for row in rows:
        row["strict_review_reasons"] = sorted(set(row["strict_review_reasons"]))
        row["base_suspicious"] = row["suspicious"] == "True"
        row["strict_safe"] = not row["base_suspicious"] and not row["strict_review_reasons"]
        row["strict_score"] = (
            float(row["canonical_quality_score"])
            + 0.30 * len(row["strict_review_reasons"])
            + 0.08 * int(row["edge_touch_count"])
            + 0.50 * int(row["cvat_occluded"])
        )


def _iou(a,b):
    ax1,ay1,ax2,ay2=a;bx1,by1,bx2,by2=b
    inter=max(0.,min(ax2,bx2)-max(ax1,bx1))*max(0.,min(ay2,by2)-max(ay1,by1))
    union=max(0.,ax2-ax1)*max(0.,ay2-ay1)+max(0.,bx2-bx1)*max(0.,by2-by1)-inter
    return inter/union if union else 0.


def _delta(a,b):
    return max(abs(x-y) for x,y in zip(a,b))


def _origin_class(group,batch,origin,first):
    generated=group=='generated_nonkitchen'
    if generated and batch in {'sam31_full','sam31_completed_forward_rerun_20260914'} and first:
        return 'gpt5.6_terra_original_anchor',True
    if not generated and batch=='sam31_full' and first:
        return 'human_original_anchor',True
    if origin=='shape':
        return ('review_correction_anchor' if generated else 'human_or_review_correction_anchor'),True
    return 'later_track_keyframe_origin_ambiguous',False


def _source_evidence(track_boxes,task,sampled):
    """Recompute original metadata-anchor and trajectory-origin associations.

    All overlap frames of the causal current track are used for association,
    not only sampled images. No selected-target or prior audit table is read.
    """
    first_box=next(iter(track_boxes.values()))[0]
    qid,category=first_box.query_id,first_box.category
    current={key:{b.frame_idx:b for b in boxes} for key,boxes in track_boxes.items()}
    raw_anchors=[];histories={};first_batch={}
    for batch in task['batches']:
        priority,name=batch['priority'],batch['name']
        for anchor in batch['anchors']:
            if anchor['query_id']!=qid or anchor['category']!=category:continue
            row={**anchor,'priority':priority,'batch':name}
            raw_anchors.append(row)
            oid=row['object_id']
            first_batch[oid]=min(first_batch.get(oid,999),priority)
        for row in batch['trajectories']:
            if row['query_id']!=qid or row['category']!=category:continue
            hkey=(priority,name,row['object_id'])
            histories.setdefault(hkey,{})[row['frame']]={'bbox':row['bbox'],'source':row['source']}
    extra_terra=defaultdict(set)
    seen=set()
    for anchor in raw_anchors:
        label,trusted=_origin_class(task['construction_group'],anchor['batch'],anchor['anchor_origin'],anchor['priority']==first_batch[anchor['object_id']])
        strict=[];broad=[]
        for key,frames in current.items():
            box=frames.get(anchor['frame'])
            if box is None or box.source_type!='cvat_track':continue
            item=(_iou(anchor['bbox'],box.bbox),key,box)
            broad.append(item)
            if key[1]==anchor['object_id']:strict.append(item)
        sbest=max(strict,default=(None,None,None),key=lambda x:x[0] if x[0] is not None else -1)
        bbest=max(broad,default=(None,None,None),key=lambda x:x[0] if x[0] is not None else -1)
        overlap,key,box=sbest
        if bbest[1] is not None and bbest[0]>=.5 and (overlap is None or bbest[0]>overlap):
            overlap,key,box=bbest
        elif key is None and len({x[1] for x in broad})==1:
            overlap,key,box=bbest
        evidence=(key,anchor['frame'],tuple(round(x,4) for x in anchor['bbox']),label,trusted)
        duplicate=evidence in seen
        seen.add(evidence)
        if key is not None and trusted and not duplicate and label=='gpt5.6_terra_original_anchor':
            if anchor['frame']!=min(current[key]):extra_terra[key].add(anchor['frame'])
    frame_origins={};associations_by_track={}
    for key,frames in current.items():
        oid=key[1];by_batch=defaultdict(list)
        # The original provenance audit associates CVAT tracks. Standalone
        # shapes remain legal GT but cannot inherit an unrelated SAM history.
        eligible_histories=histories.items() if next(iter(frames.values())).source_type=='cvat_track' else []
        for hkey,history in eligible_histories:
            overlap=sorted(set(frames)&set(history))
            if not overlap:continue
            values=[_iou(frames[f].bbox,history[f]['bbox']) for f in overlap]
            by_batch[hkey[0]].append({'hkey':hkey,'overlap':len(overlap),
                'exact':sum(_delta(frames[f].bbox,history[f]['bbox'])<=1e-4 for f in overlap),
                'high':sum(x>=.9 for x in values),'median':float(statistics.median(values)),
                'strict':hkey[2]==oid})
        associations=[]
        for priority,possible in sorted(by_batch.items()):
            possible.sort(key=lambda x:(x['high'],x['exact'],x['strict'],x['median'],x['overlap']),reverse=True)
            best=possible[0]
            if best['high']>=1:
                associations.append({**best,'confidence':'high_geometry_association'})
            elif best['strict'] and len(possible)==1 and best['median']>=.2:
                associations.append({**best,'confidence':'weak_strict_identity_association'})
        associations_by_track[key]=associations
        labels={}
        for frame in sorted(set(frames)&set(sampled)):
            chosen=None
            for assoc in sorted(associations,key=lambda x:x['hkey'][0],reverse=True):
                history=histories[assoc['hkey']]
                if frame in history:
                    chosen=(assoc,history[frame]);break
            provenance='unresolved_no_historical_frame'
            if chosen:
                assoc,history=chosen
                delta=_delta(frames[frame].bbox,history['bbox']);overlap=_iou(frames[frame].bbox,history['bbox'])
                if history['source']=='manual_anchor':
                    provenance='gpt5.6_terra_or_review_anchor' if task['construction_group']=='generated_nonkitchen' else 'human_manual_anchor'
                elif assoc['confidence']=='high_geometry_association' and (delta>1. or overlap<.98):
                    provenance='human_modified_after_sam31'
                elif delta<=1e-4 or overlap>=.999999:
                    provenance='sam31_unchanged'
                elif assoc['confidence']=='high_geometry_association':
                    provenance='sam31_small_numeric_difference'
                else:
                    provenance='possible_human_modified_weak_association'
            labels[frame]=provenance
        frame_origins[key]=labels
    return frame_origins,extra_terra,associations_by_track


def select_legacy_target(choices,causal_boxes,width,height,task):
    """Original trusted-source selection, geometry replacement and slot collapse.

    Full-human origin is accepted only from explicit annotation declarations;
    an absent trajectory never manufactures such a declaration. The original
    latest-track-initial rule remains a separate trusted condition.
    """
    grouped=defaultdict(list);track_boxes=defaultdict(list)
    for box in choices:grouped[(box.track_id,box.gt_object_id)].append(box)
    for box in causal_boxes:track_boxes[(box.track_id,box.gt_object_id)].append(box)
    sampled=sorted({box.frame_idx for box in choices})
    origins,extra_terra,associations=_source_evidence(track_boxes,task,sampled)
    declarations={(str(d['query_id']),d['category'],str(d['object_id']),str(d['track_id'])) for d in task['human_full_tracks']}
    representatives=[]
    for key,boxes in sorted(grouped.items()):
        # The original audit uses a last-write frame map, preserving the raw
        # parser's identity and source order for rare duplicate annotations.
        frame_map={b.frame_idx:b for b in boxes}
        boxes=[frame_map[f] for f in sorted(frame_map)]
        first=boxes[0];identity=(str(first.query_id),first.category,first.gt_object_id,first.track_id)
        initial=min(b.frame_idx for b in track_boxes[key])
        middle=(initial+max(b.frame_idx for b in track_boxes[key]))/2
        full_human=identity in declarations
        labels=origins[key]
        cond1=any(label=='human_manual_anchor' for label in labels.values())
        cond2=any(label=='human_modified_after_sam31' for label in labels.values())
        cond3=initial in frame_map
        cond4=bool(extra_terra[key]&set(frame_map))
        fallback=not(full_human or cond1 or cond2 or cond3 or cond4)
        rows=[{'frame':b.frame_idx,'bbox':list(b.bbox),'_box':b} for b in boxes]
        analyze_geometry(rows,width,height)
        for row in rows:
            row['bbox']=json.dumps(row['bbox']);row['review_reasons']=';'.join(row['review_reasons'])
            row['suspicious']=str(row['suspicious'])
        attach_strict_features(rows,width,height,{b.frame_idx:b.occluded for b in track_boxes[key]})
        for row in rows:
            sources=[];label=labels[row['frame']]
            if full_human:sources.append((0,'human_full_track_without_sam31'))
            if label=='human_modified_after_sam31':sources.append((0,label))
            if label in {'human_manual_anchor','gpt5.6_terra_or_review_anchor'}:sources.append((1,label))
            if row['frame']==initial:sources.append((2,'latest_state_track_initial'))
            sources.sort()
            row['trusted_source_rank']=sources[0][0] if sources else 99
            row['trusted_source_labels']=';'.join(label for _,label in sources)
        pool=rows if fallback else [r for r in rows if r['trusted_source_labels']]
        if not pool:raise ValueError('Trusted annotation track has no trusted provided frame')
        strict=[r for r in pool if r['strict_safe']];base=[r for r in pool if not r['base_suspicious']]
        candidates=strict or base or pool
        tier='strict_safe' if strict else 'base_safe_with_strict_review_flag' if base else 'all_candidates_base_suspicious'
        replacement=False
        if not fallback and tier=='all_candidates_base_suspicious':
            strict_all=[r for r in rows if r['strict_safe']];base_all=[r for r in rows if not r['base_suspicious']]
            if strict_all or base_all:
                candidates=strict_all or base_all;replacement=True
                tier='strict_safe_geometry_replacement_for_suspicious_trusted_frames' if strict_all else 'base_safe_geometry_replacement_for_suspicious_trusted_frames'
        if fallback or replacement:
            selected=min(candidates,key=lambda r:(r['strict_score'],abs(r['frame']-middle),r['frame']))
            selection_type='strict_geometry_fallback' if fallback else 'geometry_replacement_for_suspicious_trusted_frames'
        else:
            selected=min(candidates,key=lambda r:(len(r['strict_review_reasons']),r['trusted_source_rank'],r['strict_score'],abs(r['frame']-middle),r['frame']))
            selection_type=selected['trusted_source_labels']
        box=selected['_box']
        tier_rank={'strict_safe':0,
            'strict_safe_geometry_replacement_for_suspicious_trusted_frames':1,
            'base_safe_with_strict_review_flag':2,'base_safe_geometry_replacement_for_suspicious_trusted_frames':2,
            'all_candidates_base_suspicious':3}.get(tier,4)
        stable=hashlib.sha256(('train-slot-canonical-v1-20261004|'+'|'.join(map(str,[box.task_id,box.query_id,box.category,box.track_id]))).encode()).hexdigest()
        rank=(int(selected['base_suspicious']),len(selected['strict_review_reasons']),tier_rank,
            1 if fallback else 0,int(box.occluded),selected['edge_touch_count'],selected['strict_score'],
            -min(selected['area_ratio'],.50),-len(rows),stable)
        proof={'selection':selection_type,'candidate_group':'geometry_fallback' if fallback else 'trusted_evidence',
            'selection_tier':tier,'trusted_source_labels':selected['trusted_source_labels'],
            'trusted_source_rank':selected['trusted_source_rank'],'four_trusted_conditions':[cond1,cond2,cond3,cond4],
            'full_human_annotation_declared':full_human,'base_suspicious':selected['base_suspicious'],
            'strict_review_reasons':selected['strict_review_reasons'],'strict_score':selected['strict_score'],
            'area_ratio':selected['area_ratio'],'edge_touch_count':selected['edge_touch_count'],
            'provided_legal_box_count':len(rows),'causal_track_midpoint':middle,
            'frame_origin':labels[box.frame_idx],'history_associations':len(associations[key]),
            'historical_anchor_used':any(x in selected['trusted_source_labels'] for x in ['human_manual_anchor','gpt5.6','human_modified'])}
        representatives.append((rank,box,proof))
    if not representatives:raise ValueError('No legal sampled GT representative')
    _,box,proof=min(representatives,key=lambda row:row[0])
    return box,proof

