"""Original per-track Train donor representatives, rebuilt without saved choices.

Scientific helpers below are ported verbatim from object_naming.py (2026-10-12).
Reachable per-track canonical views are recomputed from current raw annotations
and annotation provenance. Additional tracks retain the original full-track,
no-query-cutoff safety/geometry ranking. No old names or donor lists are inputs.
"""
from __future__ import annotations
import collections
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from core.evaluation import official_evaluator as official
from core.data_preparation import geometry_selection as geometry
from core.data_preparation.provenance import AnnotationProvenance
from .donor_selection import scene_bucket



def identity(value):
    if value is None:
        return ""
    text = str(value).strip()
    try:
        number = float(text)
        if math.isfinite(number) and number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text

def key(task, query, category, obj, track):
    return tuple(map(identity, (task, query, category, obj, track)))

def valid_box(shape, width, height, start, stop, deleted):
    if shape.get("outside", False) or shape.get("type", "rectangle") != "rectangle":
        return None
    try:
        frame = int(shape["frame"])
        box = list(map(float, shape["points"]))
    except (KeyError, TypeError, ValueError):
        return None
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        return None
    x1, y1, x2, y2 = box
    # Match the old GT validity rule: do not clip or silently change annotations.
    # Out-of-image coordinates are quality warnings in the reused geometry code.
    if not (start <= frame <= stop and frame not in deleted and x1 < x2 and y1 < y2):
        return None
    return {"frame": frame, "bbox": box, "occluded": bool(shape.get("occluded", False))}

def enumerate_objects(annotation, task_id, categories, spec_names, old):
    """Use original identity grouping, including mutable identity splits; no Query cutoff."""
    def group_key(attrs):
        # Existing object_name is only part of CVAT identity disambiguation, never a model input.
        return (identity(old.pick(attrs, ("query_id", "queryid", "qid"))),
                identity(old.pick(attrs, ("object_id", "objectid", "gt_object_id"))),
                old.pick(attrs, ("object_name", "object", "noun", "name")))

    for track in annotation.get("tracks") or []:
        cat = categories.get(int(track.get("label_id", -1)))
        tid = identity(track.get("id"))
        if not cat or not tid:
            continue
        attrs = old.attributes_to_dict(track.get("attributes"), spec_names)
        groups = collections.defaultdict(list)
        for shape in track.get("shapes") or []:
            merged = {**attrs, **old.attributes_to_dict(shape.get("attributes"), spec_names)}
            groups[group_key(merged)].append(shape)
        if not groups:
            groups[group_key(attrs)] = []
        known = sorted((k, v) for k, v in groups.items() if k[0] and k[1])
        missing = sorted((k, v) for k, v in groups.items() if not (k[0] and k[1]))
        # Missing-identity shapes must not renumber existing :identity_N mappings.
        numbered = [(k, v, tid if len(known) == 1 else f"{tid}:identity_{i}")
                    for i, (k, v) in enumerate(known, 1)]
        numbered += [(k, v, tid if not known and len(missing) == 1 else f"{tid}:missing_identity_{i}")
                     for i, (k, v) in enumerate(missing, 1)]
        for (qid, oid, _), shapes, logical in numbered:
            yield {"task_id": int(task_id), "query_id": qid or None, "object_id": oid or None,
                   "category": cat, "track_id": logical, "raw_cvat_track_id": tid,
                   "source_type": "cvat_track", "shapes": shapes}
    standalone = collections.defaultdict(list)
    for shape in annotation.get("shapes") or []:
        cat = categories.get(int(shape.get("label_id", -1)))
        attrs = old.attributes_to_dict(shape.get("attributes"), spec_names)
        qid, oid, name = group_key(attrs)
        if cat and oid:
            standalone[(cat, qid, oid, name)].append(shape)
    for (cat, qid, oid, _), shapes in sorted(standalone.items()):
        yield {"task_id": int(task_id), "query_id": qid or None, "object_id": oid,
               "category": cat, "track_id": f"standalone:{cat.lower()}:q{qid}:o{oid}",
               "raw_cvat_track_id": None, "source_type": "standalone_shape_group", "shapes": shapes}

def representative(boxes, width, height, old, geometry, prior=None, provenance=None, human=False):
    """Preserve existing selected GT; otherwise use the original geometry/safety ranking."""
    if not boxes:
        return None, "no_valid_bbox", []
    if prior:
        frame = int(prior["selected_frame"])
        bbox = json.loads(prior["selected_bbox"])
        found = [b for b in boxes if b["frame"] == frame and b["bbox"] == bbox]
        if len(found) != 1:
            raise ValueError(f"Previous canonical no longer matches exactly one current GT: {frame}")
        warnings = [x for x in prior.get("selected_strict_review_reasons", "").split(";") if x]
        return found[0], "reused_original_track_canonical", warnings
    rows = [{"frame": b["frame"], "bbox": b["bbox"]} for b in boxes]
    rows.sort(key=lambda r: r["frame"])
    geometry.analyze_geometry(rows, width, height)
    occluded = {b["frame"]: b["occluded"] for b in boxes}
    for row in rows:
        row["bbox"] = json.dumps(row["bbox"])
        row["suspicious"] = str(row["suspicious"])
        row["review_reasons"] = ";".join(row["review_reasons"])
    old.attach_strict_features(rows, width, height, occluded)
    anchors = set()
    if provenance:
        for field in ("trusted_source_anchor_frames", "sampled_human_or_gpt_supervision_frames",
                      "sampled_human_modified_after_sam31_frames"):
            anchors.update(int(f) for f in provenance.get(field, "").split(";") if f)
        # The old selector considers the latest-state initial frame a trusted source.
        if provenance.get("initial_frame"):
            anchors.add(int(provenance["initial_frame"]))
    pool = rows if human else [r for r in rows if r["frame"] in anchors]
    trusted = bool(pool)
    if not pool:
        pool = rows
    safe = [r for r in pool if r["strict_safe"]]
    base = [r for r in pool if not r["base_suspicious"]]
    candidates = safe or base or pool
    replaced = False
    if trusted and not safe and not base:
        replacement = ([r for r in rows if r["strict_safe"]] or
                       [r for r in rows if not r["base_suspicious"]])
        if replacement:
            candidates = replacement
            replaced = True
    middle = (rows[0]["frame"] + rows[-1]["frame"]) / 2
    # Original safety/geometry features and ranking, without a new sharpness score.
    if trusted and not replaced:
        chosen = min(candidates, key=lambda r: (len(r["strict_review_reasons"]),
                     0 if human else (1 if r["frame"] in anchors and r["frame"] != rows[0]["frame"] else 2),
                     r["strict_score"], abs(r["frame"] - middle), r["frame"]))
    else:
        chosen = min(candidates, key=lambda r: (r["strict_score"], abs(r["frame"] - middle), r["frame"]))
    original = next(b for b in boxes if b["frame"] == chosen["frame"] and b["bbox"] == json.loads(chosen["bbox"]))
    return original, ("existing_quality_full_track_trusted" if trusted else "existing_quality_full_track_fallback"), chosen["strict_review_reasons"]


def _sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def _read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _known_anchors(track_boxes,task,qid,category):
    """Original audit's all-frame trusted anchor association, not a sampled list."""
    current={k:{b.frame_idx:b for b in boxes} for k,boxes in track_boxes.items()}
    anchors=[];first={};known=collections.defaultdict(set);seen=set()
    for batch in task['batches']:
        for a in batch['anchors']:
            if a['query_id']!=qid or a['category']!=category:continue
            a={**a,'batch':batch['name'],'priority':batch['priority']};anchors.append(a)
            first[a['object_id']]=min(first.get(a['object_id'],999),a['priority'])
    for a in anchors:
        label,trusted=geometry._origin_class(task['construction_group'],a['batch'],a['anchor_origin'],a['priority']==first[a['object_id']])
        strict=[];broad=[]
        for k,frames in current.items():
            b=frames.get(a['frame'])
            if b is None or b.source_type!='cvat_track':continue
            value=(geometry._iou(a['bbox'],b.bbox),k)
            broad.append(value)
            if k[1]==a['object_id']:strict.append(value)
        best=max(strict,default=(None,None),key=lambda x:x[0] if x[0] is not None else -1)
        overall=max(broad,default=(None,None),key=lambda x:x[0] if x[0] is not None else -1)
        if overall[1] is not None and overall[0]>=.5 and (best[0] is None or overall[0]>best[0]):best=overall
        elif best[1] is None and len({x[1] for x in broad})==1:best=overall
        evidence=(best[1],a['frame'],tuple(round(x,4) for x in a['bbox']),label,trusted)
        duplicate=evidence in seen;seen.add(evidence)
        if best[1] is not None and trusted and not duplicate:known[best[1]].add(a['frame'])
    return known


def rebuild_donors(root,train_tasks,scenes,*,full_train_ids=None):
    """Return original track-level units/views and exact selected-shape Reason.

    Counts emerge from raw identities. No prior canonical CSV, donor JSONL,
    historical model naming response or accepted augmentation is consulted.
    """
    root=Path(root).resolve();schema=official.build_label_schema(root/'labels.json')
    old=SimpleNamespace(attributes_to_dict=official.attributes_to_dict,pick=official.pick_attr,
        attach_strict_features=geometry.attach_strict_features)
    rows=[];excluded=[];hashes={};provenance=None
    for tid,task in sorted(train_tasks):
        ap=(root/task.get('annotation_path',f'annotations/task_{tid}.json')).resolve()
        mp=(root/task.get('data_meta_path',f'data_meta/task_{tid}.json')).resolve()
        if not ap.is_relative_to(root) or not mp.is_relative_to(root):raise ValueError('Donor source escapes benchmark root')
        annotation,meta=_read(ap),_read(mp)
        objects=[o for o in enumerate_objects(annotation,tid,schema['category_by_label_id'],schema['spec_names'],old)
            if o['category'] in {'Actionable','Infeasible'}]
        if not objects:continue
        annotation_hash=_sha(ap)
        if provenance is None:
            provenance=AnnotationProvenance(root/'annotation_provenance',
                {t[0] for t in train_tasks} if full_train_ids is None else full_train_ids)
        task_origin=provenance.task(tid)
        width,height=int(meta['frames'][0]['width']),int(meta['frames'][0]['height'])
        start,stop=int(meta.get('start_frame',0)),int(meta['stop_frame']);deleted=set(meta.get('deleted_frames') or [])
        fps=float(task.get('fps',6.0))
        video=official.VideoMeta(tid,str(task.get('name',tid)),str(tid),str(task.get('video_path','')),
            str(task.get('video_path','')),fps,'Current portable task metadata',stop-start+1,(stop-start+1)/fps,start,stop,width,height)
        skipped=[];queries,gt,_=official.parse_annotations([ap],schema,{tid:video},False,skipped)
        query_map={q.query_id:q for q in queries}
        sampled={qid:official.sample_prefix_uniform(video,q,32,135.0,'prefix')['sampled_frame_ids'] for qid,q in query_map.items()}
        causal=collections.defaultdict(list)
        for b in gt:
            if b.category in {'Actionable','Infeasible'} and b.query_id in query_map and b.frame_idx<=query_map[b.query_id].query_frame and start<=b.frame_idx<=stop and b.frame_idx not in deleted:
                causal[(b.query_id,b.category)].append(b)
        context={}
        for qcat,boxes in causal.items():
            tracks=collections.defaultdict(list)
            for b in boxes:tracks[(b.track_id,b.gt_object_id)].append(b)
            origins,_,_=geometry._source_evidence(tracks,task_origin,sampled[qcat[0]])
            context[qcat]=(tracks,origins,_known_anchors(tracks,task_origin,*qcat))
        human={(str(d['query_id']),d['category'],str(d['object_id']),str(d['track_id'])) for d in task_origin['human_full_tracks']}
        for obj in objects:
            qid,oid,category,track=obj['query_id'],obj['object_id'],obj['category'],obj['track_id']
            if qid not in query_map or oid is None:
                excluded.append({'task_id':tid,'query_id':qid,'track_id':track,'stage':'original_track_source','reason':'missing_query_or_object_identity'});continue
            raw_shapes=obj['shapes']
            boxes=[b for s in raw_shapes if (b:=valid_box(s,width,height,start,stop,deleted)) is not None]
            if len({b['frame'] for b in boxes})!=len(boxes):raise ValueError('Original donor track has duplicate bbox frames')
            current=causal.get((qid,category),[])
            specific=[b for b in current if b.track_id==track and b.gt_object_id==oid]
            provided=[b for b in specific if b.frame_idx in sampled[qid]]
            prior=None;prior_proof=None;prov=None
            if obj['source_type']=='cvat_track' and provided:
                selected,prior_proof=geometry.select_legacy_target(provided,current,width,height,task_origin)
                prior={'selected_frame':selected.frame_idx,'selected_bbox':json.dumps(list(selected.bbox)),
                    'selected_strict_review_reasons':';'.join(prior_proof['strict_review_reasons'])}
            if obj['source_type']=='cvat_track' and specific:
                _,origins,known=context[(qid,category)];tkey=(track,oid)
                labels=origins.get(tkey,{})
                supervision={f for f,label in labels.items() if label in {'human_manual_anchor','gpt5.6_terra_or_review_anchor','human_modified_after_sam31'}}
                prov={'trusted_source_anchor_frames':';'.join(map(str,sorted(known[tkey]))),
                    'sampled_human_or_gpt_supervision_frames':';'.join(map(str,sorted(supervision))),
                    'sampled_human_modified_after_sam31_frames':';'.join(str(f) for f,label in labels.items() if label=='human_modified_after_sam31'),
                    'initial_frame':str(min(b.frame_idx for b in specific))}
            chosen,method,warnings=representative(boxes,width,height,old,geometry,prior,prov,(qid,category,oid,track) in human)
            if chosen is None:
                excluded.append({'task_id':tid,'query_id':qid,'track_id':track,'stage':'original_track_source','reason':'no_valid_visible_rectangle'});continue
            exact=[s for s in raw_shapes if int(s.get('frame',-1))==chosen['frame']]
            if len(exact)!=1 or exact[0].get('outside') or max(abs(float(x)-float(y)) for x,y in zip(exact[0]['points'],chosen['bbox']))>=1e-4:
                raise ValueError('Original donor Reason must use exactly the selected representative shape and bbox')
            shape=exact[0]
            original_track=next((t for t in annotation.get('tracks') or [] if identity(t.get('id'))==obj['raw_cvat_track_id']),None)
            base=official.attributes_to_dict(original_track.get('attributes') or [],schema['spec_names']) if original_track else {}
            attrs={**base,**official.attributes_to_dict(shape.get('attributes') or [],schema['spec_names'])}
            if official.canonical_id(official.pick_attr(attrs,('query_id','queryid','qid')))!=qid or official.canonical_id(official.pick_attr(attrs,('object_id','objectid','gt_object_id')))!=oid:
                raise ValueError('Representative source attributes belong to another query/object')
            bbox=list(chosen['bbox'])
            # Preserve, never clip or replace, the original selected geometry.
            # Downstream naming/SAM can fail loudly if a source is not usable.
            rid=json.dumps(key(tid,qid,category,oid,track),separators=(',',':'))
            row=dict(id=rid,task_id=tid,query_id=qid,object_id=oid,category=category.upper(),track_id=track,track_ids=[track],
                query_text=query_map[qid].query_text,query_frame=query_map[qid].query_frame,frame_index=chosen['frame'],width=width,height=height,
                bbox_pixel=bbox,bbox_norm1000=[1000*x/(width if i%2==0 else height) for i,x in enumerate(bbox)],
                source_reason=attrs.get('reason',''),source_hop_num=attrs.get('hop_num',attrs.get('hopnum')),
                source_infeasible_category=attrs.get('category'),scene=scenes[tid],scene_bucket=scene_bucket(scenes[tid]),
                image_path=f"media/frames/task_{tid}/frame_{chosen['frame']:08d}.png",object_name=None,split='train',occluded=chosen['occluded'],
                source_attribute_frame=chosen['frame'],source_attributes=attrs,
                source_raw_track_attributes=original_track.get('attributes') if original_track else [],source_raw_shape_attributes=shape.get('attributes') or [],
                provenance=dict(annotation_path=str(ap.relative_to(root)),annotation_sha256=annotation_hash,data_meta_path=str(mp.relative_to(root)),
                    selected_track_id=track,selected_shape_id=identity(shape.get('id')) or None,raw_cvat_track_id=obj['raw_cvat_track_id'],
                    source_type=obj['source_type'],selection_method=method,selection_warnings=warnings,
                    recomputed_prior=prior_proof,source_reason_variants=sorted({official.pick_attr({**base,**official.attributes_to_dict(s.get('attributes') or [],schema['spec_names'])},('reason',)) for s in raw_shapes}),
                    selection_policy='original-object-naming-track-representative-v1',uniform32_reachability_filter=False,query_frame_cutoff=False,pixels_loaded=False))
            rows.append(row)
        hashes.update({str(ap):_sha(ap),str(mp):_sha(mp)})
    if provenance is not None:hashes.update(provenance.input_hashes)
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate original logical donor identity')
    return rows,excluded,hashes
