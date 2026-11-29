"""Three-call inference: full-window frame selection, then image naming/bbox."""
import copy,importlib.util,json,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(REPO/'core/evaluation'))
from frame_contract import parse_frame
from object_parser import parse_object_type
from scoring import bbox_only

def official():
    name='state_vig_official_evaluator'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,REPO/'core/evaluation/official_evaluator.py')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        module._released_original_multimodal_builder=module.build_multimodal_messages
    return sys.modules[name]

def worker_input(row):
    """Ground truth and canonical training choices cannot enter model prompts."""
    query={k:copy.deepcopy(row['query'][k])for k in ['task_id','query_id','query_text','query_timestamp']}
    frames=[{k:copy.deepcopy(f[k])for k in ['sample_id','original_frame_idx','timestamp','path','width','height']}for f in row['manifest']['frames']]
    return {'record_id':row['record_id'],'task_id':row['task_id'],'query_id':row['query_id'],
            'target_category':row['target_category'],'query':query,'manifest':{'frames':frames}}

def selected_rows(rows, limit=None):
    """Take an explicitly sized, ordered prefix of a benchmark export."""
    if not rows:
        raise ValueError('At least one benchmark record is required')
    if limit is None:
        return rows
    if type(limit) is not int or not 1 <= limit <= len(rows):
        raise ValueError(f'--limit must be between 1 and {len(rows)}')
    return rows[:limit]


def messages(row,phase,frames,factory,object_type=None):
    category=row['target_category'];folder=REPO/'data/prompts'
    if phase=='frame':
        msg=official()._released_original_multimodal_builder(row['query'],frames,factory,category.title())
        text=(folder/'frame_system.txt').read_text().rstrip('\n').replace('{target_category}',category)
        msg[0]['content']=[{'type':'text','text':text}];return msg
    assert phase in ('name','bbox')and len(frames)==1
    system=(folder/('image_naming_system.txt'if phase=='name'else'image_system.txt')).read_text().rstrip('\n').replace('{target_category}',category)
    user=(folder/'image_user.txt').read_text().replace('{query_text}',row['query']['query_text'])
    before,after=user.split('<image>')
    content=[{'type':'text','text':before},factory(frames[0]),{'type':'text','text':after}]
    if phase=='bbox':
        assert parse_object_type(object_type)['valid']and object_type!='NONE'
        suffix=(folder/'image_grounding_suffix.txt').read_text().rstrip('\n').replace('{object_type}',object_type)
        content.append({'type':'text','text':'\n'+suffix})
    return [{'role':'system','content':[{'type':'text','text':system}]},{'role':'user','content':content}]

def infer_one(row,generate):
    assert row==worker_input(row),'Pass only projected query/manifest fields to the worker'
    frames=row['manifest']['frames'];first=generate('frame',frames,None);selection=parse_frame(first,frames)
    out={'record_id':row['record_id'],'target_category':row['target_category'],'first_output':first,
         'selector_frame_id':selection['frame_id'],'object_type':None,'raw_output':'','logical_calls':1}
    if not selection['valid']:out['stop_reason']='invalid_frame';return out
    if selection['is_null']:out.update(raw_output='{"prediction":null}',stop_reason='null_frame');return out
    frame=next(f for f in frames if f['sample_id']==selection['frame_id'])
    noun=generate('name',[frame],None);parsed=parse_object_type(noun);out.update(name_output=noun,logical_calls=2)
    if not parsed['valid']:out['stop_reason']='invalid_object_name';return out
    if parsed['object_type']=='NONE':out.update(raw_output='{"prediction":null}',stop_reason='NONE');return out
    raw=generate('bbox',[frame],parsed['object_type']);out.update(object_type=parsed['object_type'],bbox_output=raw,logical_calls=3)
    try:out['raw_output']=bbox_only(raw,frame,official())
    except(ValueError,TypeError,KeyError):out['stop_reason']='invalid_bbox'
    return out
