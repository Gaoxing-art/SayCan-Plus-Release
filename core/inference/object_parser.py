"""Exact original noun-phrase/NONE parser."""
import json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(Path(path).read_text())

def parse_object_type(raw):
    """Conservative surface-format validation, not a GT vocabulary classifier.

    Preserve the generated phrase. Reject sets/alternatives/explanations without
    repairing output or selecting an object on the model's behalf.
    """
    if not isinstance(raw, str):
        return {'valid': False, 'object_type': None, 'error': 'not_text'}
    value = raw.strip()
    if value == 'NONE':
        return {'valid': True, 'object_type': 'NONE', 'error': ''}
    limits = read(HERE / 'config.json')
    if not value or len(value) > limits['object_type_max_characters']:
        error = 'empty_or_too_long'
    elif len(value.split()) > limits['object_type_max_words']:
        error = 'too_many_words'
    elif not re.fullmatch(r"[A-Za-z][A-Za-z'\-]*(?: [A-Za-z][A-Za-z'\-]*)*", value):
        error = 'not_single_plain_english_phrase'
    elif value.lower() in ('none', 'null', 'unknown', 'n/a'):
        error = 'invalid_sentinel'
    elif re.search(r'\b(and|or|because|since|therefore|reason|bbox|frame|prediction)\b', value, re.I):
        error = 'alternatives_or_explanation'
    elif re.match(r'(the (?:object|target|candidate) (?:is|type)|i (?:think|see|would)|there (?:is|are)|it is|object type)', value, re.I):
        error = 'explanatory_prefix'
    else:
        return {'valid': True, 'object_type': value, 'error': ''}
    return {'valid': False, 'object_type': None, 'error': error}
