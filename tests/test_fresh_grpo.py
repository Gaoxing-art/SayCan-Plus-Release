"""CPU provenance and protocol checks for newly constructed GRPO jobs.

All pixels, model bytes and generation records below are explicit synthetic
fixtures. These checks never load an actual model or invoke training/API/GPU.
"""
import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from core.grpo.preparation import prepare, verify_job, matched_parents, load_pool, TARGETS, valid_lora_targets
from core.grpo.native.common import sha, read, canonical
from core.data_preparation.benchmark import build_benchmark_inputs, materialize
from core.data_preparation.difficulty import prepare_profile, finalize_profile

REPO = Path(__file__).resolve().parents[1]


class FreshGRPO(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        # Reuse only the synthetic raw-CVAT fixture constructor, never real data.
        from tests.test_raw_benchmark_inputs import RawBenchmarkInputs
        self.raw_fixture = RawBenchmarkInputs(methodName='runTest')
        self.raw_fixture.setUp()
        raw = self.raw_fixture
        raw.write(raw.raw / 'annotations/task_1.json', {
            'tags': [raw.tag(str(q), 40) for q in range(1, 10)],
            'tracks': [raw.track(q, qid=str(q), oid='o'+str(q), shapes=[raw.shape(2*q, 0), raw.shape(2*q+1, 40)]) for q in range(1, 10)],
            'shapes': []})
        self.build = self.root / 'raw_build'
        build_benchmark_inputs(raw.raw, raw.tasks, self.build, splits=['train'])
        videos = self.root / 'external/videos'
        videos.mkdir(parents=True)
        (videos / '1.mp4').write_bytes(b'synthetic external video')
        class FixtureExtractor:
            def ensure_frames(self, request):
                for row in request['frames']:
                    path = Path(row['path'])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'synthetic-pixels-'+str(row['original_frame_idx']).encode())
            def close(self):
                pass
        materialize(self.build, videos_root=videos.parent, extractor_factory=FixtureExtractor)
        self.model = self.root / 'model'
        self.model.mkdir()
        self.write(self.model / 'config.json', {'model_type': 'qwen3_vl'})
        self.image = self.adapter('image', 'image_sft1', b'synthetic image adapter')
        self.frame = self.adapter('frame', 'frame_sft2', b'synthetic frame adapter', sha(self.image / 'adapter_model.safetensors'))
        self.scene = self.root / 'queries.csv'
        self.scene.write_text('task_id,query_id,scene,split\n'+''.join(f'1,{q},kitchen,train\n' for q in range(1,10)))
        self.profile = prepare_profile(self.build, self.frame, self.model, self.root / 'profile', scene_path=self.scene)
        job = read(self.profile)
        observations = []
        for row in read(self.profile.parent / 'query_inputs.json'):
            outputs = ['{"frame_id":"F000"}', '{"frame_id":"F001"}', '{"frame_id":"F031"}', '{"frame_id":"F001"}', '{"frame_id":"F000"}']
            observations.append(dict(record_id=row['record_id'], status='success', job_identity=job['job_identity'],
                source_row_sha256=row['source_row_sha256'], raw_outputs=outputs, generation_valid=[True]*5,
                greedy_frame_id='F000', sampled_frame_ids=['F001','F031','F001','F000']))
        measured = self.profile.parent / 'measurements.jsonl'
        measured.write_text(''.join(json.dumps(row)+'\n' for row in observations))
        self.write(self.profile.parent / 'measurements_receipt.json', dict(schema_version=1, status='COMPLETE',
            job_identity=job['job_identity'], query_inputs_sha256=job['query_inputs_sha256'],
            measurements_sha256=sha(measured), frame_adapter_sha256=job['frame_adapter_sha256'],
            unchanged_adapter=True, training_updates=0))
        self.selected = self.root / 'selected'
        finalize_profile(self.profile, self.selected)
        self.assets = self.root / 'assets'
        for name in ['verl/workers/fsdp_workers.py', 'verl/workers/actor/dp_actor.py',
                     'verl/workers/rollout/vllm_rollout_spmd.py', 'verl/models/transformers/qwen3_vl.py']:
            p = self.assets / 'vendor/EasyR1' / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('# Synthetic vendor closure fixture, never executed.\n')

    def tearDown(self):
        self.raw_fixture.tearDown()
        self.temp.cleanup()

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value)+'\n')

    def adapter(self, name, stage, weight, parent=None):
        path = self.root / name
        path.mkdir()
        (path / 'adapter_model.safetensors').write_bytes(weight)
        self.write(path / 'adapter_config.json', dict(r=16, lora_alpha=32, lora_dropout=0, target_modules=sorted(TARGETS), bias='none'))
        self.write(path / 'SAYCAN_STAGE.json', dict(stage=stage, completed=True, step=7, expected_updates=7,
            native_assistant_CE=True, version='my_new_kimi_run', adapter_sha256=sha(path / 'adapter_model.safetensors'),
            base_model_config_sha256=sha(self.model / 'config.json'), image_parent_sha256=parent,
            source_sha256=sha(self.build / 'frame_sft_train.json')))
        return path

    def args(self, **kw):
        values = dict(method='ReFiD', dataset=self.selected/'train.jsonl', assets=self.assets, model=self.model,
            frame_adapter=self.frame, image_adapter=self.image, output=self.root/'grpo', world_size=4,
            max_steps=60, experience_micro_batch=2, seed=13, selection=None)
        values.update(kw)
        return SimpleNamespace(**values)

    def test_both_methods_4_and_8_gpus_keep_global_scientific_batch(self):
        for method in ['GRPO','ReFiD','ReFiD-GRPO']:
            for world in [4,8]:
                with self.subTest(method=method, world=world):
                    path = prepare(self.args(method=method, world_size=world, output=self.root/f'{method}{world}'))
                    job = verify_job(path)
                    config = read(path.parent/'config.json')
                    self.assertEqual(job['records'],9)
                    self.assertEqual(job['parent_data_version'],'my_new_kimi_run')
                    self.assertEqual((job['prompt_batch'],job['group_size'],job['response_batch'],job['original_root_denominator']), (8,4,32,32))
                    self.assertEqual(job['correction_denominator'],8)
                    self.assertEqual(job['save_steps'],[30,60])
                    self.assertEqual(config['worker']['actor']['micro_batch_size_per_device_for_update'],4)
                    self.assertEqual(config['worker']['actor']['micro_batch_size_per_device_for_experience'],2)
                    self.assertEqual(config['worker']['ref']['micro_batch_size_per_device_for_experience'],2)
                    self.assertEqual(config['trainer']['n_gpus_per_node'],world)
                    self.assertEqual(config['worker']['rollout']['n'],4)
                    self.assertFalse(job['GPU_work'])
                    self.assertEqual(job['paper_method'],'GRPO' if method == 'GRPO' else 'ReFiD-GRPO')
                    self.assertEqual(job['variant'],'A' if method == 'GRPO' else 'C')
                    self.assertNotIn('sources',job)

    def test_one_step_smoke_commits_one_complete_scientific_batch(self):
        path = prepare(self.args(max_steps=1, world_size=8))
        job = verify_job(path)
        self.assertEqual((job['mode'], job['save_steps']), ('one_update_smoke', [1]))
        self.assertEqual((job['prompt_batch'], job['group_size'], job['response_batch']), (8, 4, 32))
        cfg = read(path.parent / 'config.json')
        self.assertEqual(cfg['trainer']['max_steps'], 1)
        self.assertTrue(cfg['worker']['reward']['reward_function'].endswith('frame_reward.py:compute_score'))

    def test_explicit_targets_must_cover_all_and_only_language_projections(self):
        targets = {f"model.language_model.layers.{layer}.{block}.{leaf}"
                   for layer in range(2)
                   for block, leaves in [('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                                         ('mlp', ('gate_proj', 'up_proj', 'down_proj'))]
                   for leaf in leaves}
        self.assertTrue(valid_lora_targets(targets, 2))
        self.assertFalse(valid_lora_targets(targets, 3))
        self.assertFalse(valid_lora_targets(targets | {'model.visual.q_proj'}, 2))
        self.assertFalse(valid_lora_targets(sorted(targets)[1:], 2))

    def test_repeat_run_is_refused_before_gpu_import_or_overwrite(self):
        from core.grpo.preparation import begin_execution
        path = prepare(self.args())
        first = begin_execution(path)
        self.assertEqual(first['records'],9)
        marker = path.parent / 'EXECUTION_REQUESTED.json'
        before = marker.read_bytes()
        with self.assertRaisesRegex(FileExistsError,'automatic resume is not enabled'):
            begin_execution(path)
        self.assertEqual(marker.read_bytes(),before)

    def test_reject_raw_candidate_pool_without_new_difficulty_profile(self):
        with self.assertRaisesRegex(ValueError,'difficulty selection'):
            prepare(self.args(dataset=self.build/'grpo_train.jsonl'))

    def test_reject_wrong_stage_or_incomplete_sft2_before_any_gpu_import(self):
        path = self.frame/'SAYCAN_STAGE.json'
        proof = read(path)
        for changes in [dict(stage='image_sft1'),dict(completed=False),dict(step=6)]:
            self.write(path,{**proof,**changes})
            with self.assertRaisesRegex(ValueError,'completed, audited'):
                matched_parents(self.frame,self.image,self.model)
        self.write(path,proof)

    def test_reject_unmatched_image_parent_and_base_model(self):
        path = self.frame/'SAYCAN_STAGE.json'
        proof = read(path)
        self.write(path,{**proof,'image_parent_sha256':'wrong'})
        with self.assertRaisesRegex(ValueError,'matched run pair'):
            matched_parents(self.frame,self.image,self.model)
        self.write(path,proof)
        self.write(self.model/'config.json',{'model_type':'qwen3_vl','changed':True})
        with self.assertRaisesRegex(ValueError,'config identities'):
            matched_parents(self.frame,self.image,self.model)

    def test_model_and_image_mutation_invalidate_prepared_job(self):
        path=prepare(self.args())
        image=Path(next(iter(read(path)['media_sha256'])))
        before=image.read_bytes()
        image.write_bytes(b'mutated fixture')
        with self.assertRaisesRegex(ValueError,'receipt changed'):
            verify_job(path)
        image.write_bytes(before)
        (self.frame/'adapter_model.safetensors').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'identity changed'):
            verify_job(path)

    def test_profile_cannot_be_reused_for_another_frame_adapter(self):
        with self.assertRaisesRegex(ValueError,'different Frame SFT2'):
            load_pool(self.selected/'train.jsonl','unmatched')

    def test_checkpoint_limit_and_microbatch_are_not_silently_changed(self):
        for kw in [dict(max_steps=120), dict(world_size=2), dict(experience_micro_batch=1)]:
            with self.assertRaises(ValueError):
                prepare(self.args(**kw))
        path=prepare(self.args(max_steps=90))
        self.assertEqual(read(path)['save_steps'],[30,60,90])

    def test_changed_config_and_new_runtime_file_fail_closed(self):
        path=prepare(self.args())
        config=path.parent/'config.json'
        config.write_text(config.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'receipt changed'):
            verify_job(path)

    def test_active_native_imports_are_closed_and_have_no_historical_paths(self):
        modules={p.stem for p in (REPO/'core/grpo/native').glob('*.py')}
        for p in (REPO/'core/grpo').rglob('*.py'):
            source=p.read_text()
            self.assertNotIn('/In-situation/',source,str(p))
            self.assertNotIn('/home/zzm/',source,str(p))
            for node in ast.walk(ast.parse(source)):
                if isinstance(node,ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module,modules,str(p))
                    self.assertNotIn('policy_canary',node.module,str(p))
        self.assertFalse((REPO/'core/grpo/native/policy_canary.py').exists())
        result=subprocess.run([sys.executable,'-c',"import tools.train_grpo,sys; assert 'torch' not in sys.modules; assert 'ray' not in sys.modules"],cwd=REPO,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':
    unittest.main()
