"""Audited OpenAI-compatible reviews; only State-Verify changes model endpoint.

No request is sent unless ``execute=True``. A caller-supplied transport receives
``(url, headers, body)`` and returns a response dictionary or raw JSON text.
There are no automatic retries: ambiguous transport failures need reconciliation.
"""
from __future__ import annotations

import base64
import copy
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path


class ExecutionRequired(RuntimeError):
    """A new paid request needs the caller's explicit execute option."""


class AmbiguousRequest(RuntimeError):
    """An earlier request may have been charged; never resend automatically."""


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def constant(_):
        raise ValueError('Nonfinite JSON constant')
    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError('Nonfinite JSON number')
        return value
    value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant,
                       parse_float=finite_float)
    if not isinstance(value, dict):
        raise ValueError('Exactly one JSON object is required')
    return value


def atomic(path, value):
    path = Path(path)
    data = canonical(value) + b'\n'
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _redact(value, secret):
    if isinstance(value, str):
        return value.replace(secret, '[REDACTED]') if secret else value
    if isinstance(value, list):
        return [_redact(x, secret) for x in value]
    if isinstance(value, dict):
        return {k: '[REDACTED]' if k.lower() in {'api_key', 'authorization', 'x-api-key'}
                else _redact(v, secret) for k, v in value.items()}
    return value


def _http(url, headers, body):
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, request, fp, code, msg, response_headers, newurl):
            # Never forward an Authorization header to a redirect destination.
            return None
    request = urllib.request.Request(url, data=canonical(body), headers=headers,
                                     method='POST')
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(request, timeout=180) as response:
        return response.read().decode('utf-8')


class Reviewer:
    def __init__(self, output, config, execute=False, transport=None):
        self.output = Path(output).resolve()
        self.config = copy.deepcopy(config)
        self.execute = execute is True
        self.transport = transport or _http
        self.cache = self.output / 'reviews'
        if self.cache.is_symlink():
            raise ValueError('Review cache must not be a symlink')
        self.cache.mkdir(parents=True, exist_ok=True)
        for key in ['common', 'state_verifiers', 'decoding', 'prompts', 'protocol_hash']:
            if key not in self.config:
                raise ValueError('Missing review configuration: ' + key)
        if not isinstance(self.config['protocol_hash'], str) or not self.config['protocol_hash']:
            raise ValueError('A frozen protocol hash is required')
        decoding = self.config['decoding']
        if set(decoding) - {'temperature', 'max_tokens', 'top_p', 'seed'}:
            raise ValueError('Unsupported decoding parameter')
        if type(decoding.get('max_tokens')) is not int or decoding['max_tokens'] < 1:
            raise ValueError('Positive max_tokens required')
        temp = decoding.get('temperature')
        if type(temp) not in (int, float) or not math.isfinite(temp) or not 0 <= temp <= 2:
            raise ValueError('Finite temperature in [0,2] required')
        canonical(self.config)

    def _endpoint(self, phase, endpoint):
        if phase == 'state_verify':
            if endpoint not in self.config['state_verifiers']:
                raise ValueError('State-Verify needs an explicit configured verifier')
            selected = self.config['state_verifiers'][endpoint]
            name = endpoint
        else:
            if endpoint is not None:
                raise ValueError('Only State-Verify may override the common endpoint')
            selected = self.config['common']
            name = 'common'
        required = {'model', 'base_url_env', 'api_key_env'}
        if not isinstance(selected, dict) or not required <= set(selected) or set(selected) - required - {'returned_model_ids'}:
            raise ValueError('Endpoint requires only model/base_url_env/api_key_env')
        if not all(isinstance(selected[k], str) and selected[k].strip() for k in required):
            raise ValueError('Invalid endpoint model/environment names')
        returned = selected.get('returned_model_ids', [selected['model']])
        if (not isinstance(returned, list) or not returned
                or any(not isinstance(v, str) or not v.strip() for v in returned)
                or len(set(returned)) != len(returned)):
            raise ValueError('returned_model_ids must be an explicit distinct nonempty string list')
        base = os.environ.get(selected['base_url_env'], '').rstrip('/')
        parsed = urllib.parse.urlsplit(base)
        local = parsed.hostname in {'localhost', '127.0.0.1', '::1'}
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or (parsed.scheme != 'https' and not (local and parsed.scheme == 'http'))):
            raise ValueError('API base must be HTTPS without credentials/query/fragment')
        known_secret = os.environ.get(selected['api_key_env'], '')
        if known_secret and known_secret in base:
            raise ValueError('API credential must not occur in the endpoint URL')
        return name, selected, base + '/chat/completions'

    def preflight(self):
        """Validate every configured endpoint/credential without network access.

        This checks configuration presence, not provider reachability, model
        availability, quota, or the truth of a provider's returned model claim.
        """
        endpoints = {}
        routes = [('common_preflight', None), *[('state_verify', arm)
                                               for arm in self.config['state_verifiers']]]
        for phase, endpoint in routes:
            name, selected, _ = self._endpoint(phase, endpoint)
            key = os.environ.get(selected['api_key_env'], '')
            if not key.strip() or '\r' in key or '\n' in key:
                raise ValueError('Missing or malformed API credential environment variable: '
                                 + selected['api_key_env'])
            endpoints[name] = dict(model=selected['model'], base_url_env=selected['base_url_env'],
                api_key_env=selected['api_key_env'], credential_present=True,
                returned_model_ids=selected.get('returned_model_ids', [selected['model']]))
        return dict(status='ENDPOINT_CONFIGURATION_PRESENT', endpoints=endpoints,
                    API_calls=0, GPU_started=False, provider_availability_verified=False)

    def review(self, phase, payload, images, *, endpoint=None, validator=None):
        if phase not in self.config['prompts']:
            raise ValueError('No frozen prompt for phase: ' + str(phase))
        system = self.config['prompts'][phase]
        if not isinstance(system, str) or not system.strip():
            raise ValueError('A nonempty frozen system prompt is required')
        endpoint_name, selected, url = self._endpoint(phase, endpoint)
        content = [{'type': 'text', 'text': canonical(payload).decode('utf-8')}]
        image_records = []
        for number, image in enumerate(images, 1):
            path = Path(image)
            raw = path.read_bytes()
            suffix = path.suffix.lower()
            media_type = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                          '.webp': 'image/webp'}.get(suffix)
            valid = ((media_type == 'image/png' and raw.startswith(b'\x89PNG\r\n\x1a\n'))
                     or (media_type == 'image/jpeg' and raw.startswith(b'\xff\xd8\xff'))
                     or (media_type == 'image/webp' and raw[:4] == b'RIFF' and raw[8:12] == b'WEBP'))
            if not valid:
                raise ValueError('Unsupported or invalid image encoding')
            image_records.append({'sha256': hashlib.sha256(raw).hexdigest(),
                                  'bytes': len(raw), 'media_type': media_type})
            content.extend([{'type': 'text', 'text': 'Image ' + str(number)},
                            {'type': 'image_url', 'image_url': {'url': 'data:' + media_type
                             + ';base64,' + base64.b64encode(raw).decode('ascii')}}])
        semantic = {'phase': phase, 'system': system, 'payload': payload,
                    'images': image_records, 'decoding': self.config['decoding'],
                    'protocol_hash': self.config['protocol_hash']}
        semantic_id = digest(semantic)
        request = {'semantic_id': semantic_id, 'semantic': semantic,
                   'endpoint': endpoint_name, 'model': selected['model'], 'url': url,
                   'allowed_returned_models': selected.get('returned_model_ids', [selected['model']]),
                   'reviewer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        request_id = digest(request)
        folder = self.cache / request_id
        if folder.is_symlink():
            raise ValueError('A review folder must not be a symlink')
        folder.mkdir(exist_ok=True)
        if not folder.resolve().is_relative_to(self.cache):
            raise ValueError('Review cache path escapes output')
        with (folder / 'request.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            request_path = folder / 'request.json'
            if request_path.exists():
                if strict_json(request_path.read_text()) != request:
                    raise ValueError('Stored request fingerprint changed')
            else:
                atomic(request_path, request)
            raw_path = folder / 'raw_response.json'
            pending = folder / 'pending.json'
            if not raw_path.exists():
                if pending.exists():
                    raise AmbiguousRequest('Earlier request has no saved response; reconcile before retrying')
                if not self.execute:
                    raise ExecutionRequired('Review prepared without network; execute=True is required')
                key = os.environ.get(selected['api_key_env'], '')
                if not key.strip() or '\r' in key or '\n' in key:
                    raise ValueError('Missing API credential environment variable: ' + selected['api_key_env'])
                if key in url:
                    raise ValueError('API credential must not occur in the endpoint URL')
                body = {'model': selected['model'], 'messages': [
                    {'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
                    **self.config['decoding']}
                atomic(pending, {'request_id': request_id, 'semantic_id': semantic_id,
                                 'started_ns': time.time_ns(), 'automatic_retries': 0})
                try:
                    raw = self.transport(url, {'Authorization': 'Bearer ' + key,
                                              'Content-Type': 'application/json'}, body)
                except Exception as exc:
                    atomic(folder / 'transport_error.json', {'exception_type': type(exc).__name__,
                           'automatic_retries': 0, 'charge_status': 'UNKNOWN'})
                    raise AmbiguousRequest('Transport failed; charge status unknown; no automatic retry') from None
                atomic(raw_path, {'request_id': request_id, 'raw': _redact(raw, key)})
            raw_record = strict_json(raw_path.read_text())
            if raw_record['request_id'] != request_id:
                raise ValueError('Stored raw response belongs to another request')
            response = raw_record['raw']
            if isinstance(response, str):
                response = strict_json(response)
            if not isinstance(response, dict):
                raise ValueError('Provider response must be an object')
            returned_model = response.get('model')
            if not isinstance(returned_model, str) or returned_model not in request['allowed_returned_models']:
                raise ValueError('Provider returned a missing or unapproved model identity')
            choices = response.get('choices')
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError('Exactly one response choice is required')
            choice = choices[0]
            if choice.get('finish_reason') != 'stop':
                raise ValueError('Incomplete provider answer; raw response retained')
            message = choice.get('message', {})
            if message.get('refusal') or message.get('tool_calls') or message.get('function_call'):
                raise ValueError('Refusal/tool invocation is not a final JSON review')
            text = message.get('content')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Empty final review')
            parsed = strict_json(text)
            result = validator(copy.deepcopy(parsed)) if validator is not None else parsed
            if not isinstance(result, dict):
                raise ValueError('Review validator must return an object')
            receipt = {'request_id': request_id, 'semantic_id': semantic_id,
                       'returned_model': returned_model,
                       'raw_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                       'parsed_sha256': digest(result), 'parsed': result}
            receipt_path = folder / 'receipt.json'
            if receipt_path.exists():
                if strict_json(receipt_path.read_text()) != receipt:
                    raise ValueError('Saved response/validation identity changed')
            else:
                atomic(receipt_path, receipt)
            return result
