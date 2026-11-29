"""Exact frame parsing/GT evaluator helpers; no workflow code."""
import json, re

def strict_json(raw):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('duplicate_key')
            out[k]=v
        return out
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in()).throw(ValueError(x)))


def parse_frame(raw,frames):
    try:
        d=strict_json(raw)
        if not isinstance(d,dict)or set(d)!={'frame_id'}:raise ValueError('frame_only_schema')
        fid=d['frame_id']
        if fid is None:return {'valid':True,'is_null':True,'frame_id':None,'original_frame_idx':None,'error':''}
        if not isinstance(fid,str)or not re.fullmatch(r'F\d{3}',fid):raise ValueError('frame_id_format')
        m={f['sample_id']:f for f in frames}
        if fid not in m:raise ValueError('frame_id_outside_supplied_frames')
        return {'valid':True,'is_null':False,'frame_id':fid,'original_frame_idx':int(m[fid]['original_frame_idx']),'error':''}
    except(ValueError,TypeError,KeyError)as exc:
        return {'valid':False,'is_null':False,'frame_id':None,'original_frame_idx':None,'error':str(exc)}


def gt_indices(r):return {int(b['frame_idx'])for t in r['gt_slot']['tracks']for b in t['boxes']}


def frame_hit(r,parsed):return bool(parsed['valid']and not parsed['is_null']and parsed['original_frame_idx']in gt_indices(r))
