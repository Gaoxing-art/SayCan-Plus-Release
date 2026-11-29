"""Frame-only reward using the repository's single inference/evaluation contract."""
import json
from core.inference import frame_contract


def contract():
    return frame_contract


def final_answer(decoded_new_tokens):
    if not isinstance(decoded_new_tokens, str):
        return None
    return decoded_new_tokens.rsplit('</think>', 1)[-1].strip()


def score_final_answer(answer, bundle):
    parsed = frame_contract.parse_frame(answer, bundle['manifest']['frames'])
    hit = frame_contract.frame_hit(bundle, parsed)
    return {'overall': float(hit), 'GT_frame_hit': float(hit),
        'protocol_valid': float(parsed['valid']), 'null_prediction': float(parsed['is_null'])}


def score_response(decoded_new_tokens, bundle):
    return score_final_answer(final_answer(decoded_new_tokens), bundle)


def compute_score(reward_input):
    return score_response(reward_input['response'], json.loads(reward_input['ground_truth']))
