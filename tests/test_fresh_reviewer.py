"""CPU-only tests; every transport is an injected fake, never a provider."""
import base64
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from core.augmentation.reviewer import AmbiguousRequest, ExecutionRequired, Reviewer, strict_json


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')


def endpoint(model):
    return {'model': model, 'base_url_env': 'FRESH_TEST_API_BASE', 'api_key_env': 'FRESH_TEST_API_KEY'}


def config():
    return {'common': endpoint('gemini-common'),
            'state_verifiers': {x: endpoint(x + '-state') for x in ['gemini', 'claude', 'kimi']},
            'decoding': {'temperature': 0, 'max_tokens': 4096},
            'prompts': {'reason_filter': 'TEXT ONLY frozen prompt',
                        'state_verify': 'Task-conditioned state verification.'},
            'protocol_hash': 'test-only-frozen-protocol'}


def response(content='{"decision":"PASS"}', finish='stop', model='gemini-state'):
    return {'model': model, 'choices': [{'finish_reason': finish, 'message': {'content': content}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}


def validate(value):
    if set(value) != {'decision'} or value['decision'] not in {'PASS', 'FAIL'}:
        raise ValueError('Bad review schema')
    return value


class FreshReviewer(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = self.root / 'reference.png'
        self.image.write_bytes(PNG)
        self.env = patch.dict(os.environ, {'FRESH_TEST_API_BASE': 'https://models.example.invalid/v1',
                                          'FRESH_TEST_API_KEY': 'test-secret-never-persisted'}, clear=False)
        self.env.start()
        self.calls = []

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def fake(self, url, headers, body):
        self.calls.append((url, copy.deepcopy(headers), copy.deepcopy(body)))
        return response(model=body['model'])

    def reviewer(self, execute=True, transport=None, cfg=None):
        return Reviewer(self.root / 'run', cfg or config(), execute=execute, transport=transport or self.fake)

    def review(self, reviewer, phase='state_verify', endpoint_name='gemini', validator=validate):
        kwargs = {'endpoint': endpoint_name} if phase == 'state_verify' else {}
        return reviewer.review(phase, {'query': 'What can I use?', 'expected_category': 'ACTIONABLE'},
                               [self.image], validator=validator, **kwargs)

    def test_state_verifiers_get_identical_messages_and_semantic_fingerprints(self):
        reviewer = self.reviewer()
        for name in ['gemini', 'claude', 'kimi']:
            self.assertEqual(self.review(reviewer, endpoint_name=name), {'decision': 'PASS'})
        self.assertEqual(len(self.calls), 3)
        bodies = [x[2] for x in self.calls]
        for body in bodies[1:]:
            self.assertEqual(body['messages'], bodies[0]['messages'])
            self.assertEqual({k: v for k, v in body.items() if k != 'model'},
                             {k: v for k, v in bodies[0].items() if k != 'model'})
        requests = [json.loads(p.read_text()) for p in (self.root / 'run/reviews').glob('*/request.json')]
        self.assertEqual(len({x['semantic_id'] for x in requests}), 1)
        self.assertEqual(len(list((self.root / 'run/reviews').glob('*/receipt.json'))), 3)
        encoded = bodies[0]['messages'][1]['content'][-1]['image_url']['url'].split(',', 1)[1]
        self.assertEqual(base64.b64decode(encoded), PNG)

    def test_common_phases_cannot_replace_model(self):
        reviewer = self.reviewer()
        self.review(reviewer, phase='reason_filter')
        self.assertEqual(self.calls[0][2]['model'], 'gemini-common')
        with self.assertRaises(ValueError):
            reviewer.review('reason_filter', {}, [], endpoint='kimi')
        with self.assertRaises(ValueError):
            reviewer.review('state_verify', {}, [])

    def test_reader_configures_common_and_state_providers_independently(self):
        cfg = config()
        cfg['common'] = dict(model='provider-a/vision', base_url_env='READER_A_BASE',
                             api_key_env='READER_A_KEY', returned_model_ids=['vision-version-7'])
        cfg['state_verifiers']['claude'] = dict(model='provider-b/deployment',
            base_url_env='READER_B_BASE', api_key_env='READER_B_KEY')
        def transport(url, headers, body):
            self.calls.append((url, copy.deepcopy(headers), copy.deepcopy(body)))
            return response(model='vision-version-7' if 'provider-a' in url else body['model'])
        with patch.dict(os.environ, {'READER_A_BASE':'https://provider-a.invalid/api/v1',
                                    'READER_A_KEY':'secret-a',
                                    'READER_B_BASE':'https://provider-b.invalid/v1',
                                    'READER_B_KEY':'secret-b'}):
            reviewer = self.reviewer(cfg=cfg, transport=transport)
            self.review(reviewer, phase='reason_filter')
            self.review(reviewer, endpoint_name='claude')
        self.assertEqual([call[0] for call in self.calls],
                         ['https://provider-a.invalid/api/v1/chat/completions',
                          'https://provider-b.invalid/v1/chat/completions'])
        self.assertEqual([call[1]['Authorization'] for call in self.calls],
                         ['Bearer secret-a', 'Bearer secret-b'])
        self.assertEqual([call[2]['model'] for call in self.calls],
                         ['provider-a/vision', 'provider-b/deployment'])
        for path in (self.root/'run').rglob('*.json'):
            self.assertNotIn('secret-a', path.read_text())
            self.assertNotIn('secret-b', path.read_text())

    def test_default_dry_mode_and_missing_credentials_make_no_calls(self):
        with self.assertRaises(ExecutionRequired): self.review(self.reviewer(execute=False))
        self.assertFalse(self.calls)
        self.assertFalse(list((self.root / 'run/reviews').glob('*/pending.json')))
        with patch.dict(os.environ, {'FRESH_TEST_API_KEY': ''}):
            with self.assertRaises(ValueError): self.review(self.reviewer())
        self.assertFalse(self.calls)

    def test_preflight_validates_all_state_endpoints_without_transport_or_credentials_output(self):
        result=self.reviewer().preflight()
        self.assertEqual(set(result['endpoints']),{'common','gemini','claude','kimi'})
        self.assertEqual(result['API_calls'],0)
        self.assertNotIn('test-secret-never-persisted',json.dumps(result))
        cfg=config()
        cfg['state_verifiers']['claude']['base_url_env']='FRESH_MISSING_STATE_BASE'
        with patch.dict(os.environ,{'FRESH_MISSING_STATE_BASE':''}):
            with self.assertRaises(ValueError): self.reviewer(cfg=cfg).preflight()
        cfg=config();cfg['state_verifiers']['kimi']['api_key_env']='FRESH_MISSING_STATE_KEY'
        with patch.dict(os.environ,{'FRESH_MISSING_STATE_KEY':''}):
            with self.assertRaises(ValueError): self.reviewer(cfg=cfg).preflight()
        with patch.dict(os.environ,{'FRESH_TEST_API_KEY':'key\ninvalid'}):
            with self.assertRaises(ValueError): self.reviewer().preflight()
        self.assertFalse(self.calls)

    def test_resume_reads_raw_and_revalidates_without_new_network(self):
        self.review(self.reviewer())
        self.review(self.reviewer(execute=False))
        self.assertEqual(len(self.calls), 1)
        def changed_validator(_): raise ValueError('Changed schema rejects')
        with self.assertRaises(ValueError): self.review(self.reviewer(), validator=changed_validator)
        self.assertEqual(len(self.calls), 1)
        self.image.write_bytes(PNG + b'new-media-identity')
        self.review(self.reviewer())
        self.assertEqual(len(self.calls), 2)

    def test_bad_json_finish_empty_and_schema_do_not_repeat_provider_calls(self):
        bad = [response('{"decision":"PASS","decision":"FAIL"}'), response('{"x":NaN}'),
               response('```json\n{"decision":"PASS"}\n```'), response('{} trailing'),
               response('', 'stop'), response('{"decision":"PASS"}', 'length'), response('{"other":1}')]
        for i, bad_response in enumerate(bad):
            with self.subTest(i=i):
                counter = []
                def fake(*_): counter.append(1); return bad_response
                reviewer = Reviewer(self.root / str(i), config(), execute=True, transport=fake)
                for _ in range(2):
                    with self.assertRaises(ValueError): self.review(reviewer)
                self.assertEqual(len(counter), 1)
                self.assertEqual(len(list((self.root / str(i) / 'reviews').glob('*/raw_response.json'))), 1)

    def test_ambiguous_transport_is_not_automatically_retried(self):
        counter = []
        def failing(*_): counter.append(1); raise TimeoutError('May have reached provider')
        reviewer = self.reviewer(transport=failing)
        for _ in range(2):
            with self.assertRaises(AmbiguousRequest): self.review(reviewer)
        self.assertEqual(len(counter), 1)

    def test_credentials_are_not_persisted_even_if_provider_echoes_them(self):
        def echo(*_):
            out = response();out['api_key'] = os.environ['FRESH_TEST_API_KEY']
            out['diagnostic'] = 'echo: ' + os.environ['FRESH_TEST_API_KEY'];return out
        self.review(self.reviewer(transport=echo))
        for p in (self.root / 'run').rglob('*.json'):
            self.assertNotIn('test-secret-never-persisted', p.read_text())

    def test_raw_text_response_is_saved_before_parsing(self):
        self.review(self.reviewer(transport=lambda *_: json.dumps(response())))
        raw = next((self.root / 'run/reviews').glob('*/raw_response.json'))
        self.assertIsInstance(json.loads(raw.read_text())['raw'], str)

    def test_tampered_raw_response_and_request_are_rejected(self):
        self.review(self.reviewer())
        folder = next((self.root / 'run/reviews').iterdir())
        raw = json.loads((folder / 'raw_response.json').read_text())
        raw['raw'] = response('{"decision":"FAIL"}')
        (folder / 'raw_response.json').write_text(json.dumps(raw))
        with self.assertRaises(ValueError): self.review(self.reviewer())
        self.assertEqual(len(self.calls), 1)

    def test_missing_mismatched_and_unapproved_returned_models_fail_closed(self):
        for i, returned in enumerate([None, 'fallback-model', 'gemini-state-extra', 'GEMINI-STATE']):
            with self.subTest(model=returned):
                counter = []
                def wrong(*_):
                    counter.append(1)
                    value = response()
                    if returned is None: value.pop('model')
                    else: value['model'] = returned
                    return value
                reviewer = Reviewer(self.root / ('model-' + str(i)), config(), execute=True, transport=wrong)
                for _ in range(2):
                    with self.assertRaises(ValueError): self.review(reviewer)
                self.assertEqual(len(counter), 1)
                self.assertTrue(list((self.root / ('model-' + str(i)) / 'reviews').glob('*/raw_response.json')))

    def test_explicit_returned_model_alias_is_exact_and_audited(self):
        cfg = config();cfg['state_verifiers']['gemini']['returned_model_ids'] = ['gemini-state-revision-2026']
        reviewer = self.reviewer(cfg=cfg, transport=lambda *_: response(model='gemini-state-revision-2026'))
        self.review(reviewer)
        receipt = json.loads(next((self.root / 'run/reviews').glob('*/receipt.json')).read_text())
        self.assertEqual(receipt['returned_model'], 'gemini-state-revision-2026')

    def test_url_credentials_queries_and_cache_symlinks_are_rejected(self):
        for bad in ['https://user:pass@example.invalid/v1', 'https://example.invalid/v1?key=x',
                    'http://example.invalid/v1', '',
                    'https://example.invalid/v1/test-secret-never-persisted']:
            with patch.dict(os.environ, {'FRESH_TEST_API_BASE': bad}):
                with self.assertRaises(ValueError): self.review(self.reviewer())
        output = self.root / 'symlink-run';output.mkdir();(output / 'reviews').symlink_to(self.root)
        with self.assertRaises(ValueError): Reviewer(output, config())
        self.assertFalse(self.calls)

    def test_two_threads_make_one_semantic_request(self):
        def delayed(*args): time.sleep(.03);return self.fake(*args)
        reviewer = self.reviewer(transport=delayed);results = [];errors = []
        def run():
            try: results.append(self.review(reviewer))
            except Exception as exc: errors.append(exc)
        threads = [threading.Thread(target=run) for _ in range(2)]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertFalse(errors)
        self.assertEqual(len(results), 2)
        self.assertEqual(len(self.calls), 1)

    def test_strict_json_rejects_non_object_and_nonfinite_values(self):
        for text in ['[]', 'null', '{"x":Infinity}', '{"x":1e999}', '{"a":1,"a":2}']:
            with self.assertRaises(ValueError): strict_json(text)


if __name__ == '__main__': unittest.main()
