"""Exercise real preparation/verification contracts with isolated source copies."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from core.augmentation import protocol
from core.augmentation.pipeline import run
from tests import test_fresh_candidates as candidate_fixture


class FreshProtocol(unittest.TestCase):
    def setUp(self):
        self.data = candidate_fixture.FreshCandidates()
        self.data.setUp()
        self.addCleanup(self.data.tearDown)
        self.data.annotation['tracks'] = [
            dict(id=10,label_id=51,attributes=self.data.attrs(qid='q1',oid='ready'),
                 shapes=[self.data.shape('ready-shape',10)]),
            dict(id=11,label_id=52,attributes=self.data.attrs(qid='q2',oid='donor',reason='needs washing',hop='1 hop'),
                 shapes=[self.data.shape('donor-shape',15)])]
        self.data.save(self.data.root/'annotations/task_1.json',self.data.annotation)
        self.assets = self.data.root/'assets'
        benchmark = self.assets/'data/benchmark'
        benchmark.mkdir(parents=True)
        for n in ['annotations','data_meta']:
            shutil.copytree(self.data.root/n,benchmark/n)
        shutil.copyfile(self.data.root/'labels.json',benchmark/'labels.json')
        self.tasks = self.data.tasks
        task_index=json.loads(self.tasks.read_text())
        task_index['results'][0].update(annotation_path='annotations/task_1.json',data_meta_path='data_meta/task_1.json')
        self.data.save(self.tasks,task_index)
        from tests.augmentation_fixture_tools import ensure_build
        self.benchmark_build,_=ensure_build(benchmark,self.tasks,self.data.root/'benchmark-generated')
        self.config = copy.deepcopy(protocol.read(protocol.REPO/'configs/augmentation/fresh.json'))
        self.config_file = self.data.root/'config.json'
        self.data.save(self.config_file,self.config)
        # Isolate source mutation tests from parallel workers and production code.
        # Real code_hashes() still hashes actual files, including the actual
        # production bytes copied here; no identity/verify function is mocked.
        runtime=self.data.root/'runtime'
        for relative in protocol.code_hashes():
            target=runtime/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(protocol.REPO/relative,target)
        self.runtime=runtime
        self.root_patch=patch.object(protocol,'ROOT',runtime/'core')
        self.repo_patch=patch.object(protocol,'REPO',runtime)
        self.root_patch.start();self.repo_patch.start()
        self.addCleanup(self.repo_patch.stop);self.addCleanup(self.root_patch.stop)
        self.counter=0

    def prepare(self,active_verifiers=None):
        self.counter+=1
        output=self.data.root/f'study-{self.counter}'
        manifest=protocol.prepare(self.assets,self.tasks,self.config_file,output,benchmark_build=self.benchmark_build,active_verifiers=active_verifiers)
        return output,manifest

    def mutate_manifest(self, output, mutate):
        p=output/'manifest.json';original=p.read_bytes()
        value=json.loads(original);mutate(value);p.write_text(json.dumps(value))
        try:
            with self.assertRaisesRegex(ValueError,'Manifest integrity'):
                protocol.verify(output)
        finally:
            p.write_bytes(original)

    def test_prepare_verify_and_plan_require_no_models_credentials_or_external_work(self):
        with patch.dict(os.environ,{},clear=True), \
             patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('network forbidden')) as network, \
             patch('socket.create_connection',side_effect=AssertionError('network forbidden')) as connection, \
             patch('subprocess.run',side_effect=AssertionError('worker forbidden')) as worker:
            output,manifest=self.prepare()
            self.assertEqual(protocol.verify(output),manifest)
            result=run(output,stage='all',execute=False)
            self.assertEqual(result['status'],'PLAN_ONLY')
            self.assertEqual(result['counts'],{'ready':1,'donors':1})
            self.assertEqual(result['API_calls'],0);self.assertFalse(result['GPU_started'])
            self.assertEqual(manifest['config']['active_verifiers'],['human'])
            self.assertEqual(result['active_verifiers'],['human'])
            self.assertNotIn('naming_path',manifest)
            self.assertFalse((output/'trusted_name_coverage.json').exists())
            self.assertFalse((output/'naming').exists())
            self.assertIn('core/augmentation/naming_worker.py',manifest['source_code'])
            network.assert_not_called();connection.assert_not_called();worker.assert_not_called()
        self.assertFalse((output/'workers').exists())
        self.assertFalse((output/'reviews').exists())

    def test_config_and_actual_code_file_changes_are_locked(self):
        output,_=self.prepare()
        self.mutate_manifest(output,lambda x:x['config'].__setitem__('seed',99))
        p=self.runtime/'core/augmentation/candidates.py'
        p.write_bytes(p.read_bytes()+b'\n# actual isolated-source mutation\n')
        with self.assertRaisesRegex(ValueError,'Implementation changed'):
            protocol.verify(output)

    def test_actual_qwen_naming_worker_is_part_of_the_source_lock(self):
        output,_=self.prepare()
        worker=self.runtime/'core/augmentation/naming_worker.py'
        self.assertTrue(worker.exists())
        worker.write_bytes(worker.read_bytes()+b'\n# isolated worker mutation\n')
        with self.assertRaisesRegex(ValueError,'Implementation changed'):
            protocol.verify(output)

    def test_default_new_runs_receive_separate_run_ids_and_fresh_recorded_seeds(self):
        self.config['seed']=None;self.data.save(self.config_file,self.config)
        with patch.object(protocol.secrets,'randbits',side_effect=[101,202]), \
             patch.object(protocol.secrets,'token_hex',side_effect=['a'*32,'b'*32]):
            first,first_manifest=self.prepare();second,second_manifest=self.prepare()
        self.assertEqual(first_manifest['config']['seed'],101)
        self.assertEqual(second_manifest['config']['seed'],202)
        self.assertNotEqual(first_manifest['run_id'],second_manifest['run_id'])
        self.assertNotEqual(first_manifest['protocol_hash'],second_manifest['protocol_hash'])
        self.assertEqual(first_manifest['seed_policy'],'fresh_per_run')
        self.assertEqual(protocol.verify(first),first_manifest)
        self.assertEqual(protocol.verify(second),second_manifest)

    def test_explicit_seed_is_recorded_but_does_not_merge_two_runs(self):
        self.config['seed']=17;self.data.save(self.config_file,self.config)
        first,first_manifest=self.prepare();second,second_manifest=self.prepare()
        self.assertEqual(first_manifest['config']['seed'],17)
        self.assertEqual(second_manifest['config']['seed'],17)
        self.assertEqual(first_manifest['seed_policy'],'explicit_user_seed')
        self.assertNotEqual(first_manifest['run_id'],second_manifest['run_id'])
        self.assertNotEqual(first_manifest['protocol_hash'],second_manifest['protocol_hash'])
        self.assertEqual(protocol.verify(first),first_manifest)
        self.assertEqual(protocol.verify(second),second_manifest)

    def test_annotations_metadata_tasks_splits_and_scene_content_are_locked(self):
        paths=[self.assets/'data/benchmark/annotations/task_1.json',
               self.assets/'data/benchmark/data_meta/task_1.json',
               self.tasks,self.tasks.parent/'queries.csv',self.assets/'data/benchmark/labels.json']
        for path in paths:
            with self.subTest(path=path.name):
                output,_=self.prepare();old=path.read_bytes()
                path.write_bytes(old+b'\n')
                try:
                    with self.assertRaisesRegex(ValueError,'Original annotation/schema/split input changed'):
                        protocol.verify(output)
                finally:
                    path.write_bytes(old)

    def test_assets_benchmark_and_task_path_bindings_are_locked(self):
        output,_=self.prepare()
        for key in ['assets','benchmark_root','tasks_path']:
            with self.subTest(key=key):
                self.mutate_manifest(output,lambda x,key=key:x.__setitem__(key,'/different-binding'))
        self.mutate_manifest(output,lambda x:x.__setitem__('run_id','c'*32))
        self.mutate_manifest(output,lambda x:x.__setitem__('seed_policy','unrecorded-policy'))

    def test_candidate_inventory_is_locked(self):
        output,_=self.prepare()
        p=output/'candidates.json';value=json.loads(p.read_text())
        value['ready'][0]['query_text']='tampered intention'
        p.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'Raw candidate inventory changed'):
            protocol.verify(output)

    def test_unknown_backend_fields_rejected_during_real_preparation(self):
        self.config['backend']['unexpected_option']='unused'
        self.data.save(self.config_file,self.config)
        with self.assertRaisesRegex(ValueError,'Unknown backend configuration fields'):
            self.prepare()
        self.assertFalse((self.data.root/'study-1').exists())

    def test_fixed_historical_names_table_is_not_a_supported_naming_mode(self):
        self.config['naming']=dict(mode='trusted_qwen27b_names',path='/old/frozen-names.json',missing_policy='exclude_with_audit')
        self.data.save(self.config_file,self.config)
        with self.assertRaises(ValueError): self.prepare()
        self.assertFalse((self.data.root/'study-1').exists())

    def test_float_attempt_budget_and_illegal_scene_policy_rejected(self):
        for key,value in [('max_placement_attempts',3.0),('scene_policy','unrestricted_train')]:
            with self.subTest(key=key):
                config=copy.deepcopy(self.config)
                if key=='scene_policy':config['pairing'][key]=value
                else:config[key]=value
                self.data.save(self.config_file,config)
                with self.assertRaises(ValueError):self.prepare()

    def test_subset_requires_the_same_build_and_never_opens_outside_train_inputs(self):
        from core.data_preparation.benchmark import build_benchmark_inputs
        benchmark = self.assets/'data/benchmark'
        tasks = protocol.read(self.tasks)
        tasks['results'].append(dict(task_id=99, split='train', annotation_path='missing-extra.json'))
        self.data.save(self.tasks, tasks)
        provenance_path = benchmark/'annotation_provenance/manifest.json'
        provenance = protocol.read(provenance_path)
        provenance['tasks'].append(dict(task_id=99, path='missing-extra.json', sha256='a'*64))
        self.data.save(provenance_path, provenance)
        subset = self.data.root/'subset-build'
        build_benchmark_inputs(benchmark, self.tasks, subset, splits=['train'], task_ids=[1])
        for task_ids in (None, [1, 1], [1, 99], [99]):
            with self.assertRaisesRegex(ValueError, 'task IDs|task-ids'):
                protocol.prepare(self.assets, self.tasks, self.config_file, self.data.root/'bad',
                                 benchmark_build=subset, task_ids=task_ids)
        target = self.data.root/'subset-study'
        model = protocol.prepare(self.assets, self.tasks, self.config_file, target,
                                 benchmark_build=subset, task_ids=[1])
        self.assertEqual(model['benchmark_build']['task_ids'], [1])
        self.assertEqual(model['benchmark_build']['train_task_ids'], [1])
        pool = protocol.read(target/'candidates.json')
        for group in ('ready', 'donors'):
            self.assertEqual({row['task_id'] for row in pool[group]}, {1})
        self.assertIn(str(provenance_path), model['inputs'])
        self.assertEqual(protocol.verify(target), model)

    def test_no_train_scope_rejected_without_reading_val_media(self):
        value=json.loads(self.tasks.read_text())
        for task in value['results']:task['split']='val'
        self.data.save(self.tasks,value)
        with self.assertRaisesRegex(ValueError,'Benchmark source changed'):
            self.prepare()
        self.assertFalse((self.data.root/'study-1').exists())

    def test_prepare_freezes_selected_verifiers_and_resume_cannot_change_them(self):
        for selected in [['claude'],['human'],['gemini','kimi']]:
            with self.subTest(selected=selected):
                output,manifest=self.prepare(active_verifiers=selected)
                self.assertEqual(manifest['config']['active_verifiers'],selected)
                self.assertEqual(protocol.verify(output),manifest)
                self.mutate_manifest(output,lambda x:x['config'].__setitem__('active_verifiers',['human','claude']))

    def test_empty_duplicate_unknown_or_nonlist_verifier_selections_are_rejected(self):
        for selected in [[],['gemini','gemini'],['unknown'],'gemini',[True]]:
            with self.subTest(selected=selected):
                with self.assertRaises(ValueError): self.prepare(active_verifiers=selected)

    def test_endpoint_registry_only_needs_selected_models(self):
        self.config['state_verifiers']={'gemini':self.config['state_verifiers']['gemini']}
        self.data.save(self.config_file,self.config)
        output,manifest=self.prepare()
        self.assertEqual(protocol.verify(output),manifest)
        with self.assertRaisesRegex(ValueError,'cover'):
            self.prepare(active_verifiers=['claude'])
        self.config['active_verifiers']=['human'];self.config['state_verifiers']={}
        self.data.save(self.config_file,self.config)
        output,manifest=self.prepare()
        self.assertEqual(protocol.verify(output),manifest)

    def test_cli_selects_routes_only_when_preparing_and_plan_preserves_them(self):
        output=self.data.root/'cli-study'
        script=Path(__file__).resolve().parents[1]/'tools/run_augmentation.py'
        command=[sys.executable,str(script),'prepare','--dataset',str(self.assets/'data/benchmark'),'--tasks',str(self.tasks),
                 '--benchmark-build',str(self.benchmark_build),'--config',str(self.config_file),'--output',str(output),'--verifiers','claude','kimi']
        prepared=subprocess.run(command,capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(prepared.stdout)['active_verifiers'],['claude','kimi'])
        planned=subprocess.run([sys.executable,str(script),'run','--output',str(output)],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(planned.stdout)['active_verifiers'],['claude','kimi'])
        self.assertEqual(json.loads(planned.stdout)['API_calls'],0)
        rejected=subprocess.run([sys.executable,str(script),'run','--output',str(output),'--verifiers','gemini'],capture_output=True,text=True)
        self.assertNotEqual(rejected.returncode,0)
        self.assertEqual(json.loads((output/'manifest.json').read_text())['config']['active_verifiers'],['claude','kimi'])


if __name__=='__main__':
    unittest.main()
