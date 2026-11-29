"""Worker-local entry point used by the unchanged EasyR1 rollout module."""
from core.grpo.native.rollout_budget import generate_budget

_last_masks=None
_prompt_seeds=None
def set_prompt_seeds(values):
    global _prompt_seeds
    _prompt_seeds=values
def generate_natural_budget(engine,inputs,params,requests,close_id,cap,total,use_tqdm=False):
    global _last_masks
    _last_masks=None
    ids,masks,stats=generate_budget(engine,inputs,params,requests,close_id,cap,total,prompt_seeds=_prompt_seeds)
    _last_masks=masks
    return ids,stats

def take_policy_masks():
    global _last_masks
    assert _last_masks is not None,'Rollout did not use the frame-only budget adapter'
    value=_last_masks;_last_masks=None;return value
