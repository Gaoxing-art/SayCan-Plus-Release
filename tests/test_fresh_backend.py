"""CPU pixel contracts and mocked worker boundaries; no model execution."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from core.augmentation.backend import NativeBackend, ExecutionRequired, clean_worker_environment
from core.augmentation.native import assets, render_assets
from core.augmentation.native.common import atomic, identity, read, sha


class FreshBackend(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        models = self.root / 'models'
        for name in ['sam2', 'flux']:
            (models / name).mkdir(parents=True)
            atomic(models / name / 'config.json', {'fixture': name})
        self.config = dict(sam2_model_path=str(models / 'sam2'), flux_model_path=str(models / 'flux'))

    def tearDown(self):
        self.temporary.cleanup()

    def fixture(self, name='run', case='same-raw-pair', execute=False):
        output = self.root / name
        backend = NativeBackend(self.config, output, execute=execute)
        images = self.root / 'originals'
        images.mkdir(exist_ok=True)
        canvas = np.full((80, 80, 3), 100, dtype=np.uint8)
        canvas[8:18, 8:18] = [10, 220, 20]
        donor = np.full((30, 30, 3), 20, dtype=np.uint8)
        donor[4:14, 4:14] = [230, 10, 20]
        rows = []
        for role, array, box in [('ready', canvas, [8,8,18,18]), ('donor', donor, [4,4,14,14])]:
            path = images / (role + '.png')
            Image.fromarray(array).save(path)
            rows.append(dict(id=role, image_path=str(path), image_sha256=sha(path),
                             width=array.shape[1], height=array.shape[0], bbox_pixel=box,
                             object_name='pan', query_text='boil potatoes', source_reason='visible contents'))
        ready, donor = rows
        mask_ready = np.zeros((80, 80), dtype=bool); mask_ready[8:18, 8:18] = True
        mask_donor = np.zeros((30, 30), dtype=bool); mask_donor[4:14, 4:14] = True
        ready_asset = assets.export_mask(ready, mask_ready, output / 'fixture/ready', {'fixture': True})
        donor_asset = assets.export_mask(donor, mask_donor, output / 'fixture/donor', {'fixture': True})
        job = dict(case_id=case, category='INFEASIBLE', ready=ready, donor=donor,
                   donor_asset=donor_asset, required_context=['A visible supporting worktop'],
                   state_cue_evidence='Existing contents must remain visible')
        return backend, job, ready_asset

    @staticmethod
    def plan(angle=0):
        return dict(destination_center_pixel=[50,50], rotation_degrees_clockwise=angle,
                    support_observation='Visible worktop', no_position_reason='')

    @staticmethod
    def fake_generation(info):
        out = Path(info['output_dir'])
        final, checks = render_assets.compose(info, Image.new('RGB', (512,512), (105,95,100)))
        path = out / 'fixture_final.png'; Image.fromarray(final).save(path)
        value = dict(case_id=info['case_id'], attempt=info['attempt'], program_pass=checks['program_pass'],
                     status='PASS' if checks['program_pass'] else 'FAIL', seed=info['seed'],
                     model_path=info['backend_fingerprint']['models']['flux']['path'], steps=28, guidance=4.0,
                     scale=1.0, requires_visual_review=True, FLUX_only_exterior_shadow_and_seams=True,
                     render_inputs_sha256=sha(out / 'render_inputs.json'),
                     final_image_path=str(path), final_image_sha256=sha(path),
                     actual_bbox_pixel=info['object_bbox_pixel'], actual_bbox_norm1000=info['object_bbox_norm1000'],
                     checks=checks, backend_fingerprint=info['backend_fingerprint'],
                     weights_content_hashed=False, fixture_not_model_output=True)
        atomic(out / 'generation.json', value)
        return value

    def test_geometry_preserves_ready_donor_and_other_background(self):
        backend, job, ready = self.fixture()
        for index, angle in enumerate([0,90,33.5]):
            info, position = backend.prepare(job, ready, self.plan(angle), [], backend.output / str(index), 1)
            self.assertTrue(position['valid'])
            value = self.fake_generation(info)
            self.assertTrue(value['program_pass'])
            checks = value['checks']
            self.assertEqual(checks['original_READY_changed_pixels'], 0)
            self.assertEqual(checks['outside_object_and_shadow_changed_pixels'], 0)
            self.assertEqual(checks['object_pixels_changed_by_FLUX'], 0)
            self.assertTrue(checks['rigid_transform_scale_one'])
            self.assertTrue(checks['transformed_mask_exact'])
            self.assertEqual(backend.render_many([info])[job['case_id']], value)

    def test_required_context_survives_plan_prepare_review_without_state_reclassification(self):
        backend, job, ready = self.fixture()
        folder = backend.output / 'attempt'
        payload, images = backend.plan_request(job, ready, [], folder)
        self.assertEqual(payload['required_context'], job['required_context'])
        self.assertEqual(len(images), 4)
        info, _ = backend.prepare(job, ready, self.plan(), [], folder, 1)
        self.assertEqual(info['required_context'], job['required_context'])
        generated = self.fake_generation(info)
        payload, images = backend.review_request(job, info, generated)
        self.assertEqual(payload['required_context'], job['required_context'])
        self.assertEqual(payload['state_cue_evidence'], job['state_cue_evidence'])
        self.assertNotIn('expected_category', payload)
        self.assertNotIn('category', payload)
        self.assertNotIn('query', payload)
        self.assertEqual(len(images), 7)

    def test_no_execute_never_launches_sam_or_flux(self):
        backend, job, ready = self.fixture()
        with mock.patch('core.augmentation.backend.subprocess.run') as launch:
            with self.assertRaises(ExecutionRequired):
                backend.segment([job['donor']])
            info, _ = backend.prepare(job, ready, self.plan(), [], backend.output / 'attempt', 1)
            with self.assertRaises(ExecutionRequired):
                backend.render_many([info])
        launch.assert_not_called()
        self.assertFalse(read(backend.output / 'backend_audit.json')['GPU_started'])

    def test_local_preflight_requires_models_weights_and_executable_without_loading_them(self):
        missing = dict(self.config, sam2_model_path=str(self.root/'missing'))
        with mock.patch('core.augmentation.backend.subprocess.run') as launch:
            with self.assertRaises(FileNotFoundError): NativeBackend(missing,self.root/'preflight-missing').preflight()
            with self.assertRaises(ValueError): NativeBackend(self.config,self.root/'preflight-empty').preflight()
            # Nonempty fixture files exercise metadata checks, not real weights.
            for name in ['sam2_model_path','flux_model_path']:
                (Path(self.config[name])/'model.safetensors').write_bytes(b'fixture-not-a-tensor')
            invalid = dict(self.config, sam2_python=str(self.root/'not-executable'))
            (self.root/'not-executable').write_text('fixture')
            with self.assertRaises(ValueError): NativeBackend(invalid,self.root/'preflight-python').preflight()
            result = NativeBackend(self.config,self.root/'preflight-good').preflight()
        launch.assert_not_called()
        self.assertFalse(result['GPU_started'])
        self.assertFalse(result['weights_content_hashed'])
        self.assertFalse(result['tensor_loadability_and_environment_compatibility_verified'])

    def test_resume_retains_worker_history_and_failure_does_not_claim_gpu_completion(self):
        backend, job, ready = self.fixture(execute=True)
        info, _ = backend.prepare(job, ready, self.plan(), [], backend.output / 'attempt', 1)
        with mock.patch('core.augmentation.backend.subprocess.run', side_effect=subprocess.CalledProcessError(1,['fixture'])):
            with self.assertRaises(subprocess.CalledProcessError): backend.render_many([info])
        before = read(backend.output/'backend_audit.json')
        self.assertIsNone(before['GPU_started'])
        self.assertEqual(before['GPU_start_status'],'REQUESTED_UNVERIFIED')
        self.assertEqual(before['events'][-1]['event'],'WORKER_FAILED')
        resumed = NativeBackend(self.config,backend.output,execute=False)
        after = read(backend.output/'backend_audit.json')
        self.assertEqual(after['events'][:-1],before['events'])
        self.assertEqual(after['events'][-1]['event'],'SESSION_PREPARED')
        self.assertIsNone(after['GPU_started'])
        self.assertIsNone(resumed.gpu_started)

    def test_mocked_render_batch_uses_two_processes_and_no_credential_environment(self):
        backend, job, ready = self.fixture(execute=True)
        infos = []
        for index in range(2):
            value = copy.deepcopy(job); value['case_id'] += str(index)
            info, _ = backend.prepare(value, ready, self.plan(), [], backend.output / str(index), 1)
            infos.append(info)
        calls = []
        def launch(command, **kwargs):
            calls.append((command, kwargs))
            if 'edit' in command:
                for info in read(command[-1]): self.fake_generation(info)
        with mock.patch.dict(os.environ, {'UNRELATED_SECRET':'fixture', 'GR_API_KEY':'fixture', 'HF_TOKEN':'fixture',
                                          'AWS_ACCESS_KEY_ID':'fixture', 'MY_MODEL_PATH':'/models/local'}):
            with mock.patch('core.augmentation.backend.subprocess.run', side_effect=launch):
                result = backend.render_many(infos)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(calls), 2)
        for command, options in calls:
            self.assertIn('-m', command)
            self.assertIn('core.augmentation.native.flux_worker', command)
            self.assertEqual(options['env']['CUDA_VISIBLE_DEVICES'], '0')
            self.assertEqual(options['env']['MY_MODEL_PATH'], '/models/local')
            self.assertEqual(options['env']['HF_HUB_OFFLINE'], '1')
            self.assertFalse({'UNRELATED_SECRET','GR_API_KEY','HF_TOKEN','AWS_ACCESS_KEY_ID'} & options['env'].keys())
        self.assertTrue(all(v['fixture_not_model_output'] for v in result.values()))

    def test_segmentation_batches_original_rows_then_verifies_same_run_cache(self):
        backend, job, _ = self.fixture(execute=True)
        row = job['donor']
        second = dict(row, id='donor2')
        calls = []
        def launch(command, **kwargs):
            calls.append(command)
            spec = read(command[-1])
            for work in spec['jobs']:
                mask = np.zeros((30,30),dtype=bool);mask[4:14,4:14]=True
                assets.export_mask(work['donor'], mask, work['output'],
                                   {'backend_contract_sha256':identity(work['contract'])})
        with mock.patch('core.augmentation.backend.subprocess.run', side_effect=launch):
            result = backend.segment([row, second])
        self.assertEqual(set(result), {'donor','donor2'})
        self.assertEqual(len(calls), 1)
        cached = NativeBackend(self.config, backend.output, execute=False)
        with mock.patch('core.augmentation.backend.subprocess.run') as launch:
            self.assertEqual(cached.segment([row, second]), result)
        launch.assert_not_called()
        self.assertFalse(cached.fingerprint['models']['sam2']['weights_content_hashed'])

    def test_cached_image_tampering_and_model_config_changes_fail_closed(self):
        backend, job, ready = self.fixture()
        info, _ = backend.prepare(job, ready, self.plan(), [], backend.output / 'attempt', 1)
        generated = self.fake_generation(info)
        path = Path(generated['final_image_path'])
        Image.new('RGB',(80,80)).save(path)
        with self.assertRaises(ValueError): backend.render_many([info])
        atomic(Path(self.config['sam2_model_path'])/'config.json', {'changed':True})
        with self.assertRaises(ValueError): backend.segment([])

    def test_generation_metadata_is_derived_from_the_locked_inputs(self):
        backend, job, ready = self.fixture()
        info, _ = backend.prepare(job, ready, self.plan(), [], backend.output / 'attempt', 1)
        original = self.fake_generation(info)
        for key, changed in [('case_id','different'), ('attempt',2), ('seed',0), ('actual_bbox_pixel',[0,0,1,1]),
                             ('actual_bbox_norm1000',[0,0,1,1]), ('model_path','/foreign'), ('scale',2.0),
                             ('steps',29), ('guidance',5.0), ('requires_visual_review',False), ('status','FAIL')]:
            atomic(Path(info['output_dir'])/'generation.json', dict(original, **{key:changed}))
            with self.assertRaises(ValueError, msg=key): backend.render_many([info])
        atomic(Path(info['output_dir'])/'generation.json', original)
        self.assertEqual(backend.render_many([info])[job['case_id']], original)

    def test_prepared_seed_and_normalized_box_must_follow_native_geometry(self):
        backend, job, ready = self.fixture()
        info, _ = backend.prepare(job, ready, self.plan(), [], backend.output / 'attempt', 1)
        for key, value in [('seed',0),('object_bbox_norm1000',[0,0,1,1])]:
            changed = dict(info, **{key:value})
            atomic(Path(info['output_dir'])/'render_inputs.json', changed)
            with self.assertRaises(ValueError): backend.render_many([changed])
        atomic(Path(info['output_dir'])/'render_inputs.json',info)

    def test_same_raw_case_has_same_edit_seed_in_different_arm_directories(self):
        first, job1, ready1 = self.fixture('arm-gemini')
        second, job2, ready2 = self.fixture('arm-claude')
        info1, _ = first.prepare(job1, ready1, self.plan(), [], first.output/'attempt', 1)
        info2, _ = second.prepare(job2, ready2, self.plan(), [], second.output/'attempt', 1)
        self.assertEqual(info1['seed'], info2['seed'])
        self.assertEqual(info1['object_bbox_pixel'], info2['object_bbox_pixel'])

    def test_unknown_configuration_and_foreign_asset_directories_are_refused(self):
        for name in ['unexpected_option', 'external_data_path']:
            with self.assertRaises(ValueError): NativeBackend(dict(self.config, **{name:'unused'}),self.root/name)
        first, job, _ = self.fixture('foreign')
        second, own_job, own_ready = self.fixture('new')
        own_job['donor_asset'] = job['donor_asset']
        with self.assertRaises(ValueError): second.plan_request(own_job, own_ready, [], second.output/'attempt')

    def test_native_imports_and_external_config_have_no_old_root_dependency(self):
        directory = Path(assets.__file__).parent
        for path in directory.glob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in {'common','assets','render_assets','rotation_geometry','placement_policy'}:
                    self.assertEqual(node.level,1,(path.name,node.module))
        environment = clean_worker_environment({'TOKEN':'fixture','PATH':'/bin','MODEL_PATH':'/models','HTTPS_PROXY':'http://u:p@proxy'})
        self.assertNotIn('TOKEN',environment)
        self.assertNotIn('HTTPS_PROXY',environment)
        self.assertEqual(environment['MODEL_PATH'],'/models')


if __name__ == '__main__':
    unittest.main()
