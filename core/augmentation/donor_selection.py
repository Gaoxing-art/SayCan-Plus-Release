"""Original ordinary donor retrieval: bucket → seeded eight → foreground → best2.

Current-run raw candidates, names and Reason results define the shared donor
pool. Each verifier receives the selected candidates from this pool.
"""
from __future__ import annotations
import random

from .protocol import identity

KITCHEN_SCENES=frozenset(('kitchen','厨房'))
NON_KITCHEN_SCENES=frozenset(('factory_or_workshop','workshop_factory','工厂或维修车间',
    'home_living','living_space','居家生活','outdoor','outdoor_activity','室外活动',
    'other_indoor','其他室内','bathroom','浴室或卫生间','office_classroom','办公室或教室',
    'retail_warehouse','商店或仓库','vehicle_transport','车辆或交通',
    'restaurant_dining','餐厅用餐区','indoor_sports','室内运动'))


def scene_bucket(scene):
    """Exact source inputs.py mapping; unknown never defaults to non-kitchen."""
    value=str(scene or '').strip().lower()
    if value in KITCHEN_SCENES:return 'kitchen'
    if value in NON_KITCHEN_SCENES:return 'non_kitchen'
    raise ValueError('Unresolved scene must not default to non_kitchen: '+repr(scene))


def sample_groups(ready,donors,reasons,seed,limit=8):
    if type(limit) is not int or limit!=8:
        raise ValueError('The original paper donor draw is at most eight per READY/state')
    if len({x['id'] for x in ready})!=len(ready) or len({x['id'] for x in donors})!=len(donors):
        raise ValueError('Duplicate current source candidates')
    if set(reasons)!={d['id'] for d in donors}:
        raise ValueError('Every current original donor requires its own Reason result')
    groups=[]
    for target in sorted(ready,key=lambda x:x['id']):
        for category in ['ACTIONABLE','INFEASIBLE']:
            # Object IDs are query scoped. The original retrieval has no
            # invented same-task/object exclusion or target-intention filter.
            pool=sorted(d['id'] for d in donors if d['category']==category
                and d['object_name']==target['object_name'] and d['scene_bucket']==target['scene_bucket'])
            order=list(pool)
            random.Random(identity([seed,target['id'],category])).shuffle(order)
            chosen=[did for did in order if reasons[did]['decision'] in {'KEEP','CONDITIONAL'}][:limit]
            groups.append({'group_id':identity([target['id'],category])[:20],'ready_id':target['id'],
                'expected_category':category,'object_name':target['object_name'],'scene_bucket':target['scene_bucket'],
                'ordinary_pool_ids':pool,'sampled_ids':chosen,'no_refill_after_gate1_or_gate2':True,
                'best2_capacity':2,'sampling':'Original seeded shuffle of sorted ordinary bucket then Reason admission'})
    return groups


def best2(group,donors,assets,foreground,client,validate,validate_request):
    """Final source protocol: canonical ID order, Gemini ranks min(2,n), once."""
    good=sorted(did for did in group['sampled_ids'] if foreground.get(did,{}).get('decision')=='PASS')
    if len(good)<=1:
        chosen=good
        selection=None
        origin='ONLY_PASSING_CANDIDATE' if good else 'NO_PASSING_CANDIDATE'
    else:
        candidates=[{'candidate_id':did,'object_name':donors[did]['object_name'],
            'expected_category':donors[did]['category'],'original_reason':donors[did]['source_reason'],
            'scene_bucket':donors[did]['scene_bucket'],'gate1':foreground[did]} for did in good]
        payload={'expected_category':group['expected_category'],'candidates':candidates}
        images=[assets[did]['foreground_path'] for did in good]
        validate_request('select_best',payload,images)
        selection=client.review('select_best',payload,images,
            validator=lambda value:validate('select_best',value,allowed_ids=good))
        chosen=selection['selected_ids']
        origin='GEMINI_BEST2_CANONICAL_DONOR_ORDER'
    if len(chosen)!=len(set(chosen)) or len(chosen)!=min(2,len(good)) or not set(chosen)<=set(good):
        raise ValueError('Best2 cannot invent, repeat, refill or exceed the current passing donors')
    return {**group,'gate1_pass_ids':good,'selected_ids':chosen,'selection_origin':origin,
        'model_selection':selection,'selection_model_called':len(good)>1}
