"""Independent CPU integration checks; model reviewers/workers are explicit fakes."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.augmentation import pipeline, prompts, protocol
from core.augmentation.backend import NativeBackend
from core.augmentation.human import HumanReviewRequired, prepare_queue
from core.augmentation.native import assets


REPO = Path(__file__).resolve().parents[1]


class FakeReviewer:
    def __init__(self, *, states=None, reason_drop=(), foreground_fail=(), foreground_uncertain=(),
                 context=(), visual='ACCEPT', context_satisfied=True):
        self.states = states or {arm: 'PASS' for arm in protocol.MODEL_ARMS}
        self.reason_drop = set(reason_drop)
        self.foreground_fail = set(foreground_fail)
        self.foreground_uncertain = set(foreground_uncertain)
        self.context = list(context)
        self.visual = visual
        self.context_satisfied = context_satisfied
        self.calls = []

    def review(self, phase, payload, images, *, endpoint=None, validator=None):
        self.calls.append(dict(phase=phase, payload=copy.deepcopy(payload), endpoint=endpoint,
                               image_bytes=[Path(p).read_bytes() for p in images]))
        if phase == 'naming':
            raise AssertionError('Qwen naming is a local per-run worker, never a Gemini naming API')
        if phase == 'reason_filter':
            decision = 'DROP' if any(key in payload['source_reason'] for key in self.reason_drop) else 'CONDITIONAL' if self.context else 'KEEP'
            value = dict(decision=decision, visible_state_evidence='visible dirt',
                         required_context=self.context, explanation='visible original source evidence')
        elif phase == 'foreground_check':
            candidate = payload['candidate_id']
            decision = 'DROP' if candidate in self.foreground_fail or candidate in self.foreground_uncertain else 'PASS'
            value = dict(decision=decision,name_match='UNCERTAIN' if candidate in self.foreground_uncertain else 'MISMATCH' if decision=='DROP' else 'CONFIRMED',
                subject_recognizable=True,state_details_recognizable=True,visual_evidence='foreground identity and cues checked',
                rejection_reason='not reliably the requested foreground' if decision=='DROP' else '')
        elif phase == 'select_best':
            value=dict(selected_ids=[c['candidate_id'] for c in payload['candidates'][:2]],selection_reason='Synthetic source-quality ranking')
        elif phase == 'state_verify':
            decision='PASS' if self.states[endpoint]=='PASS' else 'DROP'
            value = dict(decision=decision,expected_category=payload['expected_category'],rule_ids=[],
                visual_evidence='Actual retained foreground condition',state_interpretation='Use portable state, ignore old purpose',
                query_alignment='task-conditioned verification',rejection_reason='' if decision=='PASS' else 'Does not support the requested state for the target Query')
        elif phase == 'placement':
            previous = payload['previous_rejected_locations']
            value = dict(destination_center_pixel=[20 + 10 * len(previous), 20],
                         rotation_degrees_clockwise=0, support_observation='visible support', no_position_reason='')
        elif phase == 'visual_review':
            value = dict(decision=self.visual, explanation='concrete visible feedback for a different location',
                         ready_preserved=True, foreground_preserved=True, physical_valid=True,
                         required_context_checks=[dict(requirement=x, satisfied=self.context_satisfied,
                                                       evidence='visible supporting context')
                                                  for x in payload['required_context']])
        else:
            raise AssertionError('Unexpected phase ' + phase)
        return validator(value) if validator else value


class FakeBackend:
    def __init__(self, output, *, segment_fail=()):
        self.output = Path(output) / 'workers'
        self.segment_fail = set(segment_fail)
        self.events = []
        self.rendered = []
        self.plan_requests = []

    def segment(self, rows):
        rows = list(rows)
        self.events.append(('segment', [x['id'] for x in rows]))
        result = {}
        for row in rows:
            if row['id'] in self.segment_fail:
                result[row['id']] = dict(status='EMPTY_MASK')
                continue
            image = self.output / 'fake_masks' / (row['id'] + '.png')
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.open(row['image_path']).save(image)
            result[row['id']] = dict(status='PASS', foreground_path=str(image),
                                    files_sha256={str(image): protocol.sha(image)})
        return result

    def plan_request(self, job, ready_asset, previous, out):
        self.events.append(('plan_request', job['case_id']))
        self.plan_requests.append(copy.deepcopy(previous))
        out = Path(out)
        if not out.resolve().is_relative_to(self.output.resolve()):
            raise ValueError('Renderer path is outside workers')
        out.mkdir(parents=True, exist_ok=True)
        payload = dict(case_id=job['case_id'], required_context=job['required_context'],
                       previous_rejected_locations=copy.deepcopy(previous))
        return payload, [job['ready']['image_path'], job['donor_asset']['foreground_path']]

    def prepare(self, job, ready_asset, plan, previous, out, attempt):
        self.events.append(('prepare', job['case_id'], attempt))
        x, y = plan['destination_center_pixel']
        box = [x-4, y-4, x+4, y+4]
        if any(p.get('bbox_pixel') == box for p in previous):
            raise ValueError('A rejected location cannot be repeated')
        info = dict(case_id=job['case_id'], attempt=attempt, output_dir=str(out),
                    seed=int(protocol.identity([job['case_id'], attempt])[:8], 16),
                    object_bbox_pixel=box,
                    object_bbox_norm1000=[v / (64 if i % 2 == 0 else 48) * 1000 for i, v in enumerate(box)])
        return info, dict(valid=True, bbox_pixel=box)

    def render_many(self, infos, gpu='0'):
        result = {}
        for info in infos:
            self.events.append(('render', info['case_id'], info['attempt']))
            self.rendered.append(copy.deepcopy(info))
            file = Path(info['output_dir']) / 'added_final.png'
            Image.new('RGB', (64, 48), (20, 30, info['attempt'])).save(file)
            result[info['case_id']] = dict(program_pass=True, case_id=info['case_id'],
                actual_bbox_pixel=info['object_bbox_pixel'], actual_bbox_norm1000=info['object_bbox_norm1000'],
                final_image_path=str(file), final_image_sha256=protocol.sha(file), checks={'program_pass': True})
        return result

    def review_request(self, job, info, generation):
        self.events.append(('review_request', job['case_id']))
        return dict(case_id=job['case_id'], required_context=job['required_context']), [generation['final_image_path']]


class FakeNamer:
    """Exercise real per-run naming/receipt code, replacing only the GPU process."""
    def __init__(self):
        self.worker_specs=[]

    def __call__(self, output, manifest, rows, execute=False, gpu='0'):
        from core.augmentation import naming
        def worker(command, *args, **kwargs):
            if '--spec' not in command or 'core.augmentation.naming_worker' not in command:
                raise AssertionError('Unexpected worker launch in naming-only fake')
            spec=protocol.read(command[command.index('--spec')+1])
            self.worker_specs.append(copy.deepcopy(spec))
            for row in spec['rows']:
                if row.get('object_name') is not None:
                    raise AssertionError('Naming inputs must be new raw candidates, not a prefilled name table')
                if not Path(row['image_path']).resolve().is_relative_to(Path(output).resolve()):
                    raise AssertionError('Naming must consume this run\'s new original media')
                naming.write_result(spec,row,dict(status='success',object_name='cup',raw_response='cup',
                    generated_tokens=1,length_cap_hit=False,eos_found=True,error=''))
            return subprocess.CompletedProcess(command,0)
        with patch('core.augmentation.naming.subprocess.run',side_effect=worker):
            return naming.generate_names(output,manifest,rows,execute=execute,gpu=gpu)


class FreshPipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name) / 'study'
        self.output.mkdir()
        self.config = protocol.read(REPO / 'configs/augmentation/fresh.json')
        # These regression tests deliberately exercise the optional full study.
        # The paper configuration selects Human State-Verify.
        self.config['active_verifiers']=list(protocol.ARMS)
        self.namer=FakeNamer()

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self, donor_ids=('donor',), categories=None):
        categories = categories or {}
        source = self.output / 'original-source.json'
        protocol.atomic(source, {'fixture': 'raw annotation input identity'})
        tasks = self.output / 'original-tasks.json'
        protocol.atomic(tasks, {'results': []})
        rows = []
        for number, candidate in enumerate(('ready', *donor_ids), 1):
            category = 'READY' if candidate == 'ready' else categories.get(candidate, 'ACTIONABLE')
            relative = 'media/frames/task_' + str(number) + '/frame_00000000.png'
            rows.append(dict(id=candidate, task_id=number, query_id='1', object_id='1', track_ids=[str(number)],
                split='train', category=category, query_text='What can I drink from?', query_frame=1, frame_index=0,
                width=64, height=48, bbox_pixel=[2,2,10,10], bbox_norm1000=[31.25,41.6667,156.25,208.3333],
                source_reason='' if category == 'READY' else 'Needs washing '+candidate, source_hop_num='1 hop',
                source_infeasible_category='', image_path=relative, object_name=None, scene_bucket='kitchen',
                provenance={'source': 'original Train fixture; no old acceptance data',
                            'selected_track_id':str(number),'annotation_sha256':protocol.sha(source)}))
        from tests.augmentation_fixture_tools import build_for_rows
        fixture_assets,tasks,benchmark_build=build_for_rows(self.output,rows)
        targets=protocol.read(benchmark_build/'sft_targets.json')
        ready_target=next(x for x in targets if x['category']=='READY')
        rows[0]['id']=ready_target['id']
        for row in rows:
            annotation=fixture_assets/f"data/benchmark/annotations/task_{row['task_id']}.json"
            row['provenance']['annotation_sha256']=protocol.sha(annotation)
        pool = dict(ready=rows[:1], donors=rows[1:], excluded=[])
        # One-byte model file is a CPU test metadata fixture, never a real model.
        model=self.output/'synthetic-qwen-model';model.mkdir()
        protocol.atomic(model/'config.json',dict(model_type='qwen3_5',architectures=['Qwen3_5ForConditionalGeneration'],
            text_config=dict(hidden_size=5120,intermediate_size=17408,num_hidden_layers=64,
                             num_attention_heads=24,num_key_value_heads=4,head_dim=256,vocab_size=248320)))
        (model/'model.safetensors').write_bytes(b'x')
        self.config['naming']['python']=sys.executable
        self.config['naming']['model_path']=str(model)
        self.config['seed']=17
        core = dict(version=protocol.VERSION, run_id='a'*32,seed_policy='explicit_user_seed',config=self.config, prompts=prompts.PROMPTS,
                    source_code=protocol.code_hashes(), inputs={str(source): protocol.sha(source), str(tasks): protocol.sha(tasks)},
                    pool_sha256=protocol.identity(pool), assets=str(fixture_assets), benchmark_root=str(fixture_assets/'data/benchmark'),
                    tasks_path=str(tasks),benchmark_build=dict(path=str(benchmark_build),manifest_sha256=protocol.sha(benchmark_build/'manifest.json'),
                        targets_sha256=protocol.sha(benchmark_build/'sft_targets.json'),canonical_ready=1))
        manifest = dict(**core, protocol_hash=protocol.identity(core), old_acceptance_inputs_used=False,
                        historical_results_applicable=False)
        protocol.atomic(self.output/'manifest.json', manifest)
        protocol.atomic(self.output/'candidates.json', pool)
        bound = []
        for number, row in enumerate(rows):
            file = self.output / row['image_path'];file.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB',(64,48),(100 + number, 80, 40)).save(file)
            with Image.open(file) as image: pixels = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
            bound.append(dict(row, source_image_relative=row['image_path'], image_path=str(file),
                              image_sha256=protocol.sha(file), decoded_pixels_sha256=pixels))
        protocol.atomic(self.output/'original_media.json', bound)
        protocol.atomic(self.output/'media_receipt.json', dict(protocol_hash=manifest['protocol_hash'], rows_sha256=protocol.identity(bound)))
        protocol.verify(self.output)
        return manifest, bound

    def run_fake(self, reviewer=None, backend=None, stage='all', human='PASS'):
        reviewer = reviewer or FakeReviewer()
        backend = backend or FakeBackend(self.output)
        named=pipeline.run(self.output,execute=True,stage='naming',namer=self.namer)
        if stage=='naming': return named,reviewer,backend
        common=pipeline.run(self.output,execute=True,stage='common',reviewer=reviewer,backend=backend)
        if stage=='common': return common,reviewer,backend
        # Synthetic unit-study decisions only. Production never fills this file;
        # an actual researcher must supply a complete reviewed document.
        manifest=protocol.verify(self.output);prefix=protocol.read(self.output/'common_prefix.json')
        if 'human' in manifest['config']['active_verifiers']:
            prepare_queue(self.output,manifest,prefix)
            reviews=self.output/'human/reviews.json'
            if not reviews.exists():
                template=protocol.read(self.output/'human/response_template.json')
                for row in template['reviews']:
                    row.update(reviewed=True,decision=human,reviewer_id='synthetic-unit-test-reviewer',
                               explanation='Explicit synthetic decision for this isolated CPU fixture')
                protocol.atomic(reviews,template)
        result = pipeline.run(self.output, execute=True, stage=stage, reviewer=reviewer, backend=backend)
        return result, reviewer, backend

    def test_pass_reject_uncertain_cohort_is_identical_and_only_pass_is_exported(self):
        self.fixture()
        reviewer = FakeReviewer(states=dict(gemini='PASS', claude='REJECT', kimi='UNCERTAIN'))
        result, reviewer, backend = self.run_fake(reviewer)
        self.assertEqual(result['accepted'], dict(human=1, gemini=1, claude=0, kimi=0))
        calls = [x for x in reviewer.calls if x['phase'] == 'state_verify']
        self.assertEqual([x['endpoint'] for x in calls], [arm for arm in self.config['active_verifiers'] if arm!='human'])
        for call in calls[1:]:
            self.assertEqual(call['payload'], calls[0]['payload'])
            self.assertEqual(call['image_bytes'], calls[0]['image_bytes'])
        self.assertEqual(len(backend.rendered), 1)
        self.assertEqual(len(protocol.read(self.output/'accepted/gemini.json')),1)
        self.assertEqual(protocol.read(self.output/'accepted/claude.json'),[])
        self.assertEqual(protocol.read(self.output/'accepted/kimi.json'),[])
        self.assertEqual(len(protocol.read(self.output/'accepted/human.json')),1)
        queue=protocol.read(self.output/'human/queue.json')
        self.assertEqual(queue['cases'][0]['payload'],calls[0]['payload'])
        self.assertEqual([Path(x['path']).read_bytes() for x in queue['cases'][0]['images']],calls[0]['image_bytes'])
        self.assertFalse(any(x['phase']=='naming' for x in reviewer.calls))

    def test_four_passing_arms_share_one_generation_and_seed(self):
        self.fixture()
        result, reviewer, backend = self.run_fake()
        self.assertEqual(result['accepted'], dict(human=1, gemini=1, claude=1, kimi=1))
        self.assertEqual(len(backend.rendered), 1)
        rows = [protocol.read(self.output/'accepted'/ (arm+'.json'))[0] for arm in protocol.ARMS]
        self.assertEqual(len({x['final_image_sha256'] for x in rows}),1)
        self.assertEqual(len({x['final_image_path'] for x in rows}),1)
        info = backend.rendered[0]
        self.assertEqual(info['seed'], int(protocol.identity([info['case_id'],1])[:8],16))
        self.assertFalse(any('arm' in k or 'verifier' in k for k in info))

    def test_completed_cohort_exports_four_current_image_training_records(self):
        self.fixture()
        self.run_fake(FakeReviewer(states=dict(gemini='PASS',claude='REJECT',kimi='UNCERTAIN')))
        dest=self.output/'exported-training.json'
        completed=subprocess.run([sys.executable,str(REPO/'tools/build_fresh_augmentation_dataset.py'),
                                  '--run',str(self.output),'--verifier','gemini','--output',str(dest)],
                                 capture_output=True,text=True,check=True)
        rows=protocol.read(dest)
        self.assertEqual(len(rows),4)
        audit=protocol.read(dest.with_suffix('.audit.json'))
        self.assertEqual(audit['accepted_scenes'],1)
        self.assertEqual(audit['original_ready_pairs_removed'],0)
        self.assertIs(audit['historical_SFT_pair_IDs_used'],False)
        self.assertEqual(len({row['images'][0] for row in rows}),1)
        self.assertIn('"accepted_scenes": 1',completed.stdout)

    def test_original_base_option_uses_this_run_raw_images_and_generated_names(self):
        from tests.test_canonical_image_base import CanonicalFixture
        fixture=CanonicalFixture(self)
        fixture.augment()
        dest=fixture.root/'with-current-originals.json'
        fixture.cli(dest,'--verifier','gemini','--include-original-base',
                    '--benchmark-build',fixture.build)
        rows=protocol.read(dest);audit=protocol.read(dest.with_suffix('.audit.json'))
        self.assertEqual(audit['original_records'],4)
        self.assertEqual(audit['new_scene_records'],4)
        self.assertEqual(audit['original_ready_pairs_removed'],1)
        self.assertEqual(len(rows),6)
        donor_image=next(r['image_path'] for r in protocol.read(fixture.build/'sft_targets.json')
                         if r['category']=='ACTIONABLE')
        self.assertEqual({row['images'][0] for row in rows[:2]},{donor_image})
        self.assertTrue(audit['canonical']['shared_Image_and_Frame_SFT_representatives'])
        for row in rows[:2]:
            self.assertTrue(Path(row['images'][0]).resolve().is_relative_to(fixture.build))
        for row in rows[2:]:
            self.assertTrue(Path(row['images'][0]).resolve().is_relative_to(fixture.run))

    def test_original_only_export_needs_new_naming_but_no_gemini_or_human_stage(self):
        from tests.test_canonical_image_base import CanonicalFixture
        fixture=CanonicalFixture(self)
        dest=fixture.root/'current-original-only.json'
        fixture.cli(dest,'--original-only','--benchmark-build',fixture.build)
        rows=protocol.read(dest);audit=protocol.read(dest.with_suffix('.audit.json'))
        self.assertEqual(len(rows),4)
        self.assertEqual(audit['named_sources'],2)
        self.assertIs(audit['historical_names_used'],False)
        self.assertTrue(audit['canonical']['shared_Image_and_Frame_SFT_representatives'])
        self.assertFalse((fixture.run/'human/reviews.json').exists())
        self.assertFalse((fixture.run/'common_prefix.json').exists())
        self.assertFalse((fixture.run/'reviews').exists())

    def test_completed_accepted_file_or_image_tampering_fails_before_calls(self):
        self.fixture()
        _,reviewer,backend=self.run_fake()
        path=self.output/'accepted/gemini.json';saved=path.read_bytes();rows=protocol.read(path)
        rows[0]['actual_bbox_norm1000']=[0,0,1000,1000];protocol.atomic(path,rows)
        before=(len(reviewer.calls),len(backend.events))
        with self.assertRaises(ValueError): self.run_fake(reviewer,backend)
        self.assertEqual((len(reviewer.calls),len(backend.events)),before)
        path.write_bytes(saved)
        final=Path(protocol.read(path)[0]['final_image_path'])
        Image.new('RGB',(64,48),'blue').save(final)
        with self.assertRaises(ValueError): self.run_fake(reviewer,backend)
        self.assertEqual((len(reviewer.calls),len(backend.events)),before)

    def test_all_nonpassing_state_decisions_do_not_render(self):
        self.fixture()
        reviewer = FakeReviewer(states=dict(gemini='REJECT', claude='UNCERTAIN', kimi='REJECT'))
        result, _, backend = self.run_fake(reviewer,human='REJECT')
        self.assertEqual(result['unique_generated_accepted'],0)
        self.assertEqual(backend.rendered,[])
        self.assertFalse(any(x[0] == 'plan_request' for x in backend.events))

    def test_only_human_passing_can_enter_shared_render_without_model_pass(self):
        self.fixture()
        reviewer=FakeReviewer(states={arm:'REJECT' for arm in protocol.MODEL_ARMS})
        result,_,backend=self.run_fake(reviewer,human='PASS')
        self.assertEqual(result['accepted'],dict(human=1,gemini=0,claude=0,kimi=0))
        self.assertEqual(len(backend.rendered),1)

    def test_missing_human_review_stops_before_model_state_calls(self):
        self.fixture();reviewer=FakeReviewer();backend=FakeBackend(self.output)
        self.run_fake(reviewer,backend,stage='common')
        before=len(reviewer.calls)
        with self.assertRaises(HumanReviewRequired):
            pipeline.run(self.output,execute=True,stage='state',reviewer=reviewer,backend=backend)
        self.assertEqual(len(reviewer.calls),before)
        self.assertFalse(any(x['phase']=='state_verify' for x in reviewer.calls))
        self.assertEqual(backend.rendered,[])

    def test_changed_human_file_on_completed_resume_fails_before_calls(self):
        self.fixture();_,reviewer,backend=self.run_fake()
        value=protocol.read(self.output/'human/reviews.json')
        value['reviews'][0]['decision']='REJECT';protocol.atomic(self.output/'human/reviews.json',value)
        before=(len(reviewer.calls),len(backend.events))
        with self.assertRaises(ValueError): self.run_fake(reviewer,backend)
        self.assertEqual((len(reviewer.calls),len(backend.events)),before)

    def test_reason_foreground_and_segmentation_failures_do_not_enter_state(self):
        ids = ('keep', 'reason-drop', 'foreground-fail', 'foreground-uncertain', 'segment-empty')
        self.fixture(ids)
        reviewer = FakeReviewer(reason_drop=['reason-drop'], foreground_fail=['foreground-fail'],
                                foreground_uncertain=['foreground-uncertain'])
        backend = FakeBackend(self.output,segment_fail=['segment-empty'])
        _, reviewer, _ = self.run_fake(reviewer,backend,stage='state')
        prefix = protocol.read(self.output/'common_prefix.json')
        self.assertEqual([x['donor']['id'] for x in prefix['jobs']],['keep'])
        self.assertEqual(len([x for x in reviewer.calls if x['phase']=='state_verify']),3)
        self.assertEqual({x['id'] for x in prefix['exclusions']},set(ids)-{'keep'})

    def test_context_must_be_preserved_through_final_acceptance(self):
        self.fixture()
        reviewer = FakeReviewer(context=['active burner'],context_satisfied=False)
        with self.assertRaises(ValueError): self.run_fake(reviewer)
        state = [x for x in reviewer.calls if x['phase']=='state_verify']
        placement = [x for x in reviewer.calls if x['phase']=='placement']
        final = [x for x in reviewer.calls if x['phase']=='visual_review']
        for call in state:
            self.assertNotIn('required_context',call['payload'])
            self.assertEqual(len(call['image_bytes']),1)
        for call in placement + final:
            self.assertEqual(call['payload']['required_context'],['active burner'])
        self.assertFalse((self.output/'COMPLETE.json').exists())
        self.assertFalse((self.output/'accepted/gemini.json').exists())

    def test_three_failed_placements_get_previous_feedback_and_then_stop(self):
        self.fixture()
        _, reviewer, backend = self.run_fake(FakeReviewer(visual='REJECT'))
        self.assertEqual([x['attempt'] for x in backend.rendered],[1,2,3])
        self.assertEqual(len({tuple(x['object_bbox_pixel']) for x in backend.rendered}),3)
        self.assertEqual([len(x) for x in backend.plan_requests],[0,1,2])
        self.assertIn('concrete visible feedback',backend.plan_requests[1][0]['feedback'])
        self.assertTrue(all(protocol.read(self.output/'accepted'/(arm+'.json'))==[] for arm in protocol.ARMS))

    def test_resume_adds_no_review_or_backend_calls(self):
        self.fixture()
        expected, reviewer, backend = self.run_fake()
        before = (len(reviewer.calls),len(backend.events),len(self.namer.worker_specs))
        actual, _, _ = self.run_fake(reviewer,backend)
        self.assertEqual(actual,expected)
        self.assertEqual((len(reviewer.calls),len(backend.events),len(self.namer.worker_specs)),before)

    def test_media_registry_and_pixels_tampering_fails_before_calls(self):
        self.fixture()
        rows = protocol.read(self.output/'original_media.json')
        image = Path(rows[0]['image_path']);Image.new('RGB',(64,48),'blue').save(image)
        rows[0]['image_sha256']=protocol.sha(image)
        with Image.open(image) as im: rows[0]['decoded_pixels_sha256']=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
        protocol.atomic(self.output/'original_media.json',rows)
        reviewer,backend = FakeReviewer(),FakeBackend(self.output)
        with self.assertRaises(ValueError): self.run_fake(reviewer,backend)
        self.assertEqual(reviewer.calls,[]);self.assertEqual(backend.events,[])

    def test_stage_tampering_is_rejected_before_any_new_call(self):
        self.fixture()
        _, reviewer, backend = self.run_fake()
        for name in ['common_prefix','state_verification','COMPLETE']:
            with self.subTest(stage=name):
                file = self.output/(name+'.json');saved=file.read_bytes();value=protocol.read(file)
                value['review_tamper_marker']=True;protocol.atomic(file,value)
                before=(len(reviewer.calls),len(backend.events))
                with self.assertRaises(ValueError): self.run_fake(reviewer,backend)
                self.assertEqual((len(reviewer.calls),len(backend.events)),before)
                file.write_bytes(saved)

    def test_manifest_execution_path_tampering_is_rejected_before_calls(self):
        self.fixture()
        manifest=protocol.read(self.output/'manifest.json');manifest['tasks_path']=str(self.output/'another-tasks.json')
        protocol.atomic(self.output/'manifest.json',manifest)
        reviewer,backend=FakeReviewer(),FakeBackend(self.output)
        with self.assertRaises(ValueError): self.run_fake(reviewer,backend)
        self.assertEqual(reviewer.calls,[]);self.assertEqual(backend.events,[])

    def test_default_run_without_execute_is_plan_only(self):
        self.fixture()
        with patch('core.augmentation.pipeline.Reviewer', side_effect=AssertionError('No reviewer construction')):
            with patch('core.augmentation.backend.NativeBackend', side_effect=AssertionError('No backend construction')):
                result=pipeline.run(self.output)
        self.assertEqual(result['status'],'PLAN_ONLY')
        self.assertEqual(result['API_calls'],0);self.assertIs(result['GPU_started'],False)
        self.assertFalse((self.output/'common_prefix.json').exists())

    def test_common_requires_this_run_naming_without_implicit_gpu_or_fallback(self):
        from core.augmentation.naming import NamingRequired
        self.fixture();reviewer=FakeReviewer();backend=FakeBackend(self.output)
        with self.assertRaises(NamingRequired):
            pipeline.run(self.output,execute=True,stage='common',reviewer=reviewer,backend=backend,namer=self.namer)
        self.assertEqual(self.namer.worker_specs,[])
        self.assertEqual(reviewer.calls,[]);self.assertEqual(backend.events,[])

    def test_all_stage_first_generates_current_names_then_stops_for_real_human_review(self):
        self.fixture();reviewer=FakeReviewer();backend=FakeBackend(self.output)
        with self.assertRaises(HumanReviewRequired):
            pipeline.run(self.output,execute=True,stage='all',reviewer=reviewer,backend=backend,namer=self.namer)
        self.assertEqual(len(self.namer.worker_specs),1)
        self.assertTrue((self.output/'naming/receipt.json').is_file())
        self.assertTrue((self.output/'common_prefix.json').is_file())
        self.assertTrue((self.output/'human/queue.json').is_file())
        self.assertFalse((self.output/'human/reviews.json').exists())
        self.assertFalse(any(x['phase']=='state_verify' for x in reviewer.calls))

    def test_naming_stage_uses_new_frames_and_real_per_run_receipt_code(self):
        from core.augmentation.naming import load_names
        manifest,rows=self.fixture()
        self.run_fake(stage='naming')
        self.assertEqual(len(self.namer.worker_specs),1)
        spec=self.namer.worker_specs[0]
        self.assertEqual(len(spec['rows']),2)
        self.assertTrue(all(Path(r['image_path']).resolve().is_relative_to(self.output) for r in spec['rows']))
        self.assertTrue(all(r.get('object_name') is None for r in spec['rows']))
        named,excluded=load_names(self.output,manifest,rows)
        self.assertEqual([r['object_name'] for r in named],['cup','cup'])
        self.assertEqual(excluded,[])
        self.assertTrue((self.output/'naming/receipt.json').is_file())
        self.assertFalse((self.output/'trusted-synthetic-qwen-nouns.json').exists())
        self.run_fake(stage='naming')
        self.assertEqual(len(self.namer.worker_specs),1)

    def test_changed_current_naming_record_is_rejected_before_paid_calls(self):
        self.fixture();self.run_fake(stage='naming')
        record=next(Path(self.namer.worker_specs[0]['records_dir']).glob('*.json'))
        value=protocol.read(record);value['object_name']='bowl';protocol.atomic(record,value)
        reviewer=FakeReviewer();backend=FakeBackend(self.output)
        with self.assertRaises(ValueError):
            pipeline.run(self.output,execute=True,stage='common',reviewer=reviewer,backend=backend)
        self.assertEqual(reviewer.calls,[]);self.assertEqual(backend.events,[])

    def test_completed_prefix_still_checks_current_naming_before_any_new_call(self):
        self.fixture();_,reviewer,backend=self.run_fake()
        record=next(Path(self.namer.worker_specs[0]['records_dir']).glob('*.json'))
        value=protocol.read(record);value['object_name']='bowl';protocol.atomic(record,value)
        before=(len(reviewer.calls),len(backend.events),len(self.namer.worker_specs))
        with self.assertRaises(ValueError):
            pipeline.run(self.output,execute=True,stage='common',reviewer=reviewer,backend=backend)
        self.assertEqual((len(reviewer.calls),len(backend.events),len(self.namer.worker_specs)),before)

    def test_real_native_backend_cpu_preparation_uses_workers_render_root(self):
        _, rows=self.fixture()
        config=copy.deepcopy(self.config['backend'])
        config['sam2_model_path']=str(self.output/'missing-sam-model')
        config['flux_model_path']=str(self.output/'missing-flux-model')
        backend=NativeBackend(config,self.output/'workers',execute=False)
        import numpy as np
        mask=np.zeros((48,64),dtype=bool);mask[2:10,2:10]=True
        ready,donor=[dict(x,object_name='cup') for x in rows]
        ready_asset=assets.export_mask(ready,mask,backend.output/'fixture-ready',{'CPU_fixture':True})
        donor_asset=assets.export_mask(donor,mask,backend.output/'fixture-donor',{'CPU_fixture':True})
        job=dict(case_id='native-path-fixture',ready=ready,donor=donor,category='ACTIONABLE',
                 donor_asset=donor_asset,required_context=['visible support'])
        folder=self.output/'workers/renders/native-path-fixture/attempt-1'
        payload,images=backend.plan_request(job,ready_asset,[],folder)
        self.assertEqual(payload['required_context'],['visible support'])
        self.assertTrue(all(Path(x).exists() for x in images))
        plan=dict(destination_center_pixel=[30,20],rotation_degrees_clockwise=0,
                  support_observation='visible flat support',no_position_reason='')
        info,position=backend.prepare(job,ready_asset,plan,[],folder,1)
        self.assertTrue(position['valid'])
        self.assertEqual(info['required_context'],['visible support'])
        self.assertTrue(Path(info['output_dir']).resolve().is_relative_to(backend.output))
        self.assertIs(backend.gpu_started,False)
        with self.assertRaises(ValueError):
            backend.plan_request(job,ready_asset,[],self.output/'renders/outside-workers')


if __name__ == '__main__': unittest.main()
