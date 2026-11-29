"""Explicit manual State-Verify on the same frozen cohort shown to model arms.

Only this run's ``human/reviews.json`` is imported. The generated response
template contains no decisions and is never used as an acceptance source.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
from pathlib import Path

from .protocol import canonical, freeze, identity, read, sha
from .reviewer import strict_json


class HumanReviewRequired(RuntimeError):
    """The shared cohort still needs an explicit complete human review."""


def _folder(output):
    output = Path(output).resolve()
    folder = output / 'human'
    if folder.is_symlink():
        raise ValueError('Human review directory must belong to this run')
    folder.mkdir(parents=True, exist_ok=True)
    if not folder.resolve().is_relative_to(output):
        raise ValueError('Human review directory escapes this run')
    return output, folder


def _local_file(folder, name):
    file = folder / name
    if file.is_symlink() or not file.resolve().is_relative_to(folder):
        raise ValueError('Human review files must be local regular files')
    if file.exists() and not file.is_file():
        raise ValueError('Expected a regular human review file')
    return file


def _queue(output, manifest, prefix):
    from .pipeline import load_stage, state_inputs
    if prefix.get('protocol_hash') != manifest['protocol_hash']:
        raise ValueError('Human cohort belongs to another protocol')
    sealed = load_stage(output, 'common_prefix', manifest)
    if sealed != prefix:
        raise ValueError('Human queue must use the sealed common cohort')
    ids = [job['case_id'] for job in prefix['jobs']]
    if any(not isinstance(case, str) or not case.strip() for case in ids) or len(set(ids)) != len(ids):
        raise ValueError('Human cohort case IDs must be distinct nonempty strings')
    prompt = manifest['prompts']['state_verify']
    decoding = manifest['config']['decoding']
    cases = []
    for job in prefix['jobs']:
        payload, paths = state_inputs(job)
        foreground = job['donor_asset']['foreground_path']
        expected = [job['donor_asset']['files_sha256'][foreground]]
        if len(paths) != len(expected):
            raise ValueError('State-Verify image contract changed; update the explicit human display mapping')
        images = []
        for number, (path, expected_sha) in enumerate(zip(paths, expected), 1):
            file = Path(path).resolve()
            if not file.is_relative_to(output) or not file.is_file() or sha(file) != expected_sha:
                raise ValueError('Human State-Verify media changed or comes from another run')
            images.append(dict(index=number, path=str(file), sha256=expected_sha, bytes=file.stat().st_size))
        input_sha = identity(dict(prompt=prompt, payload=payload,
                                  images_sha256=[item['sha256'] for item in images], decoding=decoding))
        cases.append(dict(case_id=job['case_id'], protocol_hash=manifest['protocol_hash'],
                          input_sha256=input_sha, payload=payload,
                          user_text=canonical(payload), images=images))
    return dict(schema_version=1, protocol_hash=manifest['protocol_hash'],
                common_prefix_sha256=identity(prefix), phase='state_verify',
                system_prompt=prompt, model_decoding_parameters=decoding,
                human_uses_model_decoding=False, cases=cases)


def prepare_queue(output, manifest, prefix):
    """Create immutable display inputs and a null decision template; no calls."""
    if 'human' not in manifest['config']['active_verifiers']:
        raise ValueError('Human is not selected in this frozen run; prepare a new run to add it')
    output, folder = _folder(output)
    with (folder / '.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queue = _queue(output, manifest, prefix)
        queue_path = _local_file(folder, 'queue.json')
        if not queue_path.exists() and any((output / name).exists() for name in ['state_verification.json', 'COMPLETE.json']):
            raise ValueError('Cannot add a new human cohort after State-Verify; prepare a new study')
        freeze(queue_path, queue)
        freeze(_local_file(folder, 'queue.receipt.json'), dict(schema_version=1,
               protocol_hash=manifest['protocol_hash'], common_prefix_sha256=identity(prefix),
               queue_sha256=identity(queue)))
        template = dict(schema_version=1, protocol_hash=manifest['protocol_hash'],
                        queue_sha256=identity(queue), reviews=[dict(case_id=case['case_id'],
                        input_sha256=case['input_sha256'], protocol_hash=manifest['protocol_hash'],
                        reviewed=False, decision=None, reviewer_id='', explanation='') for case in queue['cases']])
        freeze(_local_file(folder, 'response_template.json'), template)
        # The operator copies the template to reviews.json. Never create or
        # overwrite that user-maintained file, even if it is incomplete.
        _local_file(folder, 'reviews.json')
        return copy.deepcopy(queue)


def load_decisions(output, manifest, prefix):
    """Import a complete explicit manual review, retaining its byte checksum.

    Once imported, any changed decision document needs a new study. Incomplete
    documents never receive a completion receipt or implicit PASS decisions.
    """
    if 'human' not in manifest['config']['active_verifiers']:
        raise ValueError('Human is not selected in this frozen run; no historical reviews are imported')
    output, folder = _folder(output)
    queue = prepare_queue(output, manifest, prefix)
    with (folder / '.import.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = _local_file(folder, 'reviews.json')
        receipt_path = _local_file(folder, 'decisions.receipt.json')
        if not path.exists():
            raise HumanReviewRequired('Copy human/response_template.json to human/reviews.json and review every case')
        if not receipt_path.exists() and any((output / name).exists() for name in ['state_verification.json', 'COMPLETE.json']):
            raise ValueError('Human review cannot be attached after model decisions; prepare a new study')
        raw = path.read_bytes()
        review_sha = hashlib.sha256(raw).hexdigest()
        document = strict_json(raw.decode('utf-8'))
        if (set(document) != {'schema_version', 'protocol_hash', 'queue_sha256', 'reviews'}
                or type(document['schema_version']) is not int or document['schema_version'] != 1):
            raise ValueError('Unknown human review document schema')
        if document['protocol_hash'] != manifest['protocol_hash'] or document['queue_sha256'] != identity(queue):
            raise ValueError('Human review belongs to different frozen inputs')
        reviews = document['reviews']
        if not isinstance(reviews, list):
            raise ValueError('Human reviews must be a case list')
        expected = {case['case_id']: case for case in queue['cases']}
        decisions = {}
        pending = []
        required = {'case_id', 'input_sha256', 'protocol_hash', 'reviewed', 'decision', 'reviewer_id', 'explanation'}
        for review in reviews:
            if not isinstance(review, dict) or set(review) != required:
                raise ValueError('Unknown human case schema')
            case = review['case_id']
            if not isinstance(case, str) or case not in expected or case in decisions:
                raise ValueError('Unknown, historical or duplicate human case ID')
            if review['protocol_hash'] != manifest['protocol_hash'] or review['input_sha256'] != expected[case]['input_sha256']:
                raise ValueError('Human case input fingerprint changed')
            if review['decision'] is not None and (not isinstance(review['decision'], str)
                                                   or review['decision'] not in {'PASS', 'REJECT', 'UNCERTAIN'}):
                raise ValueError('Human decision must be PASS, REJECT or UNCERTAIN')
            for key in ['reviewer_id', 'explanation']:
                if not isinstance(review[key], str):
                    raise ValueError('Human reviewer ID and explanation must be strings')
            if (review['reviewed'] is not True or review['decision'] is None
                    or not review['reviewer_id'].strip() or not review['explanation'].strip()):
                pending.append(case)
            decisions[case] = copy.deepcopy(review)
        if set(decisions) != set(expected) or pending:
            raise HumanReviewRequired('Human State-Verify is incomplete; no decisions are admitted')
        receipt = dict(schema_version=1, protocol_hash=manifest['protocol_hash'],
                       common_prefix_sha256=identity(prefix), queue_sha256=identity(queue),
                       reviews_file='human/reviews.json', reviews_file_sha256=review_sha,
                       decisions_sha256=identity(decisions), cases=len(decisions))
        if sha(path) != review_sha:
            raise ValueError('Human review file changed during import')
        freeze(receipt_path, receipt)
        if sha(path) != review_sha:
            raise ValueError('Human review file changed during import')
        return decisions
