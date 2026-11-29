"""Physical per-root deletion. GT is used only by the training coordinator."""
import copy
import json
import re
from core.grpo.native.common import canonical

G=8


def gt_ids(bundle):
    gt={int(b['frame_idx'])for t in bundle['gt_slot']['tracks']for b in t['boxes']}
    return [f['sample_id']for f in bundle['manifest']['frames']if int(f['original_frame_idx'])in gt]


def validate_row(row):
    b=json.loads(row['answer']);fs=b['manifest']['frames'];ms=json.loads(row['prompt'])
    assert len(ms)==2 and [m['role']for m in ms]==['system','user']
    assert len(fs)==len(row['images']) and len({f['sample_id']for f in fs})==len(fs)
    assert [int(f['original_frame_idx'])for f in fs]==sorted({int(f['original_frame_idx'])for f in fs})
    parts=ms[1]['content']; pairs=[]
    for j,p in enumerate(parts):
        if p['type']=='image':
            assert j>0 and parts[j-1]['type']=='text'
            match=re.fullmatch(r'\[(F\d{3})\s*\|\s*timestamp=([^\]]+)s\]',parts[j-1]['text'])
            assert match,'Unrecognized frame header; do not guess how to prune'
            pairs.append((match[1],j-1,j))
    assert [p[0]for p in pairs]==[f['sample_id']for f in fs]
    return b,ms,pairs


def branch(row,first_frame_id,variant='B',intervention_allowed=True):
    b,ms,pairs=validate_row(row);fs=b['manifest']['frames']
    supplied=[f['sample_id']for f in fs];gt=gt_ids(b)
    assert gt and len(gt)<len(fs),'Training requires reachable, non-all-GT windows'
    hit=int(isinstance(first_frame_id,str)and first_frame_id in gt)
    result={'first_reward':hit,'second_valid':False,'child_row':None,'removed_frame_id':None,
            'remaining_GT_ids':None,'initial_GT_count':len(gt),'initial_frame_count':len(fs),
            'semantic_context_preservation_verified':False}
    if variant=='A':result['reason']='A_SINGLE_ROUND';return result
    assert variant=='B'
    if first_frame_id not in supplied:
        result['reason']='INVALID_FIRST_NO_DELETION';return result
    if hit and len(gt)==1:
        result['reason']='UNIQUE_GT_SUCCESS_TERMINAL';return result
    if not intervention_allowed:
        result['reason']='KNOWN_INVALID_INTERVENTION_MASKED';return result
    removed=supplied.index(first_frame_id);child=copy.deepcopy(row)
    cb=copy.deepcopy(b);cm=copy.deepcopy(ms)
    _,header,image=pairs[removed]
    cm[1]['content']=[part for j,part in enumerate(cm[1]['content'])if j not in (header,image)]
    child['images']=[path for j,path in enumerate(row['images'])if j!=removed]
    cb['manifest']['frames']=[f for j,f in enumerate(fs)if j!=removed]
    child['prompt']=json.dumps(cm,ensure_ascii=False)
    child['answer']=json.dumps(cb,ensure_ascii=False,separators=(',',':'))
    # Keep original identifiers and times, the query, target state and system text.
    after,actual,_=validate_row(child)
    assert actual[0]==ms[0] and len(child['images'])==len(row['images'])-1
    assert gt_ids(after) and first_frame_id not in [f['sample_id']for f in after['manifest']['frames']]
    assert gt_ids(after)==[f for f in gt if f!=first_frame_id]
    result.update(second_valid=True,child_row=child,removed_frame_id=first_frame_id,
                  remaining_GT_ids=gt_ids(after),
                  remaining_frame_count=len(child['images']),remaining_GT_count=len(gt_ids(after)),
                  reason='REMOVE_CORRECT_MULTI_GT'if hit else'REMOVE_WRONG_DISTRACTOR',
                  child_view_sha256=canonical({'prompt':child['prompt'],'images':child['images']}))
    return result


def trajectory_log(r1,c2,valid,aux_weight):
    assert r1 in (0,1)and c2 in (None,0,1)
    assert bool(valid)==(c2 is not None)
    # Telemetry only. Do not normalize this scalar to compute policy advantage.
    return r1+aux_weight*(2*r1-1)*c2 if valid else float(r1)


def seed_for(seed,step,record_id,root_index,turn):
    return int(canonical([seed,step,record_id,root_index,turn])[:8],16)%(2**31)

