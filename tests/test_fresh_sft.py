"""CPU SFT preparation/lineage checks with generated pixels and metadata adapters."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from core.training import preparation as sft


PUBLIC_REPO=Path(__file__).resolve().parents[1]


class FreshSFT(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.model=self.root/'synthetic-backbone';self.model.mkdir()
        sft.write(self.model/'config.json',dict(model_type='qwen3_vl',synthetic_metadata_only=True))
        self.data=self.root/'new-labels';self.data.mkdir()
        self.images=[]
        for index in range(3):
            path=self.data/'pixels'/f'{index}.png';path.parent.mkdir(exist_ok=True)
            Image.new('RGB',(12,10),(30+index,80,100)).save(path);self.images.append(path)
        # Runtime mutation tests edit isolated copies, never production files.
        self.runtime=self.root/'runtime'
        shutil.copytree(PUBLIC_REPO/'configs/sft',self.runtime/'configs/sft')
        for relative in ['core/preparation.py','core/training/train_release.py','tools/train_sft.py']:
            target=self.runtime/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(PUBLIC_REPO/relative,target)
        self.repo_patch=patch.object(sft,'REPO',self.runtime);self.repo_patch.start()
        self.addCleanup(self.repo_patch.stop)
        self.counter=0

    def records(self,count=1,stage='image',answer=None):
        images=[str(p.relative_to(self.data)) for p in (self.images[:1] if stage=='image' else self.images)]
        target=answer if answer is not None else 'cup' if stage=='image' else '{"frame_id":"F002"}'
        return [dict(id=f'synthetic-{i}',messages=[dict(role='system',content='Use the supplied image(s).'),
                     dict(role='user',content='\n'.join('<image>' for _ in images)+'\nChoose the requested target.'),
                     dict(role='assistant',content=target)],images=images) for i in range(count)]

    def args(self,stage='image',count=1,rows=None,parent=None,**overrides):
        self.counter+=1
        source=self.data/f'dataset-{self.counter}.json';sft.write(source,rows if rows is not None else self.records(count,stage))
        result=SimpleNamespace(stage=stage,dataset=source,model=self.model,
            output=self.root/f'job-{self.counter}',image_parent=parent,run_name='new-gemini',
            world_size=4,micro_batch=4,accumulation=1,seed=17,recipe='base')
        for key,value in overrides.items():setattr(result,key,value)
        return result

    def parent(self,**changes):
        self.counter+=1;parent=self.root/f'fake-parent-{self.counter}';parent.mkdir()
        # Not a safetensors payload. CPU preparation hashes bytes only.
        (parent/'adapter_model.safetensors').write_bytes(b'CPU-metadata-fixture-no-tensors')
        proof=dict(stage='image_sft1',version='new-gemini',paper_recipe='base',step=4,expected_updates=4,completed=True,
                   adapter_sha256=sft.sha(parent/'adapter_model.safetensors'),
                   base_model_config_sha256=sft.sha(self.model/'config.json'),native_assistant_CE=True)
        proof.update(changes);sft.write(parent/'SAYCAN_STAGE.json',proof)
        return parent

    def test_dynamic_record_counts_and_epoch_updates(self):
        for count,world,micro,accum,per_epoch,total in [(1,4,4,1,1,2),(17,4,4,1,2,4),
                                                     (33,4,4,1,3,6),(32,2,4,2,2,4)]:
            with self.subTest(records=count,world=world,accumulation=accum):
                args=self.args(count=count,world_size=world,micro_batch=micro,accumulation=accum)
                job=sft.read(sft.prepare(args));cfg=sft.read(args.output/'config.json')
                self.assertEqual(job['records'],count);self.assertEqual(job['global_batch'],world*micro*accum)
                self.assertEqual(job['updates_per_epoch'],per_epoch);self.assertEqual(job['expected_updates'],total)
                self.assertEqual(cfg['num_train_epochs'],2.0);self.assertEqual(cfg['learning_rate'],2e-4)
                self.assertEqual(cfg['per_device_train_batch_size'],micro)

    def test_relative_media_paths_resolve_from_dataset_and_labels_remain_exact(self):
        args=self.args(count=2);source=sft.read(args.dataset)
        with patch('os.getcwd',return_value='/unrelated-working-directory'):
            jobfile=sft.prepare(args)
        rows=sft.read(args.output/'data/train.json')
        self.assertEqual(rows[0]['images'],[str(self.images[0].resolve())])
        self.assertEqual(rows[0]['messages'],source[0]['messages'])
        self.assertEqual(sft.verify_job(jobfile)['image_data_origin'],'reader_generated')

    def test_placeholder_count_and_roles_must_match_the_user_images(self):
        bad=[]
        row=self.records()[0];row['messages'][1]['content']='No image placeholder';bad.append(row)
        row=self.records()[0];row['messages'][1]['content']='<image><image>';bad.append(row)
        row=self.records()[0];row['messages'][1]['content']='Choose target';row['messages'][2]['content']='<image>cup';bad.append(row)
        row=self.records()[0];row['messages'][1]['content']='Choose target';row['messages'][0]['content']='<image>system';bad.append(row)
        for row in bad:
            with self.subTest(row=row):
                args=self.args(rows=[row])
                with self.assertRaises(ValueError):sft.prepare(args)
                self.assertFalse(args.output.exists())

    def test_frame_targets_are_only_ascii_fids_within_the_supplied_window(self):
        valid=self.args(stage='frame',parent=self.parent())
        jobfile=sft.prepare(valid);job=sft.verify_job(jobfile);cfg=sft.read(valid.output/'config.json')
        self.assertEqual(job['stage'],'frame_sft2');self.assertEqual(cfg['learning_rate'],1e-4)
        self.assertEqual(sft.read(valid.output/'data/train.json')[0]['messages'][-1]['content'],'{"frame_id":"F002"}')
        for answer in ['{"frame_id":"F003"}','{"frame_id":"F999"}','{"frame_id":null}',
                       '{"frame_id":1}','{"frame_id":"F-01"}','{"frame_id":"F٠٠١"}',
                       '{"frame_id":"F001","bbox":[0,0,1,1]}',
                       '{"frame_id":"F000","frame_id":"F001"}','cup']:
            with self.subTest(answer=answer):
                args=self.args(stage='frame',parent=self.parent(),rows=self.records(stage='frame',answer=answer))
                with self.assertRaises((ValueError,TypeError)):sft.prepare(args)

    def test_frame_requires_matching_completed_image_sft1_and_backbone(self):
        for changes in [dict(stage='frame_sft2'),dict(version='another-run'),dict(adapter_sha256='wrong'),
                        dict(base_model_config_sha256='wrong'),dict(native_assistant_CE=False),
                        dict(completed=False),dict(step=0),dict(step=2),dict(step=True),dict(expected_updates=0)]:
            with self.subTest(changes=changes):
                args=self.args(stage='frame',parent=self.parent(**changes))
                with self.assertRaises(ValueError):sft.prepare(args)
                self.assertFalse(args.output.exists())

    def test_frame_missing_parent_or_receipt_fails_before_output(self):
        args=self.args(stage='frame')
        with self.assertRaises(ValueError):sft.prepare(args)
        parent=self.parent();(parent/'SAYCAN_STAGE.json').unlink()
        args=self.args(stage='frame',parent=parent)
        with self.assertRaises(FileNotFoundError):sft.prepare(args)

    def test_image_sft_starts_at_backbone_without_any_adapter_parent(self):
        args=self.args(parent=self.parent())
        with self.assertRaises(ValueError):sft.prepare(args)
        args=self.args();job=sft.read(sft.prepare(args));cfg=sft.read(args.output/'config.json')
        self.assertIsNone(job['image_parent_sha256']);self.assertNotIn('adapter_name_or_path',cfg)

    def test_naming_model_cannot_be_used_as_sft_backbone(self):
        sft.write(self.model/'config.json',dict(model_type='qwen3_5'))
        with self.assertRaises(ValueError):sft.prepare(self.args())

    def test_invalid_record_schema_empty_data_or_missing_media_fails(self):
        bad=[[],{},[dict(messages=[],images=[])]]
        row=self.records()[0];row['images']=['missing.png'];bad.append([row])
        row=self.records()[0];row['messages'][2]['role']='user';bad.append([row])
        row=self.records()[0];row['images']*=2;row['messages'][1]['content']='<image><image>';bad.append([row])
        for rows in bad:
            with self.subTest(rows=rows):
                args=self.args(rows=rows)
                with self.assertRaises((ValueError,FileNotFoundError)):sft.prepare(args)

    def test_nonimage_media_is_rejected_before_any_output(self):
        self.images[0].write_bytes(b'not image pixels')
        args=self.args()
        with self.assertRaises((ValueError,OSError)):sft.prepare(args)
        self.assertFalse(args.output.exists())

    def test_dataset_changed_while_validating_is_rejected_before_output(self):
        args=self.args();native=sft.validate_records
        def mutate_after_validation(rows,stage,source):
            result=native(rows,stage,source);source.write_bytes(source.read_bytes()+b'\n');return result
        with patch.object(sft,'validate_records',side_effect=mutate_after_validation):
            with self.assertRaisesRegex(ValueError,'Dataset changed during preparation'):sft.prepare(args)
        self.assertFalse(args.output.exists())

    def test_prepared_data_config_source_backbone_and_dataset_info_mutations_fail(self):
        for target in ['data/train.json','config.json','source','base','data/dataset_info.json']:
            with self.subTest(target=target):
                args=self.args();jobfile=sft.prepare(args)
                path=args.dataset if target=='source' else self.model/'config.json' if target=='base' else args.output/target
                original=path.read_bytes();path.write_bytes(original+b'\n')
                try:
                    with self.assertRaises(ValueError):sft.verify_job(jobfile)
                finally:path.write_bytes(original)

    def test_media_and_generation_audit_mutations_fail(self):
        args=self.args();audit=args.dataset.with_suffix('.audit.json');sft.write(audit,{'synthetic_new_generation':True})
        jobfile=sft.prepare(args)
        image=self.images[0];original=image.read_bytes();image.write_bytes(original+b'\n')
        with self.assertRaises(ValueError):sft.verify_job(jobfile)
        image.write_bytes(original);audit.write_bytes(audit.read_bytes()+b'\n')
        with self.assertRaises(ValueError):sft.verify_job(jobfile)

    def test_job_metadata_and_runtime_source_mutations_fail(self):
        args=self.args();jobfile=sft.prepare(args);original=jobfile.read_bytes()
        job=sft.read(jobfile);job['version']='changed-after-prepare';sft.write(jobfile,job)
        with self.assertRaisesRegex(ValueError,'job metadata'):sft.verify_job(jobfile)
        jobfile.write_bytes(original)
        file=self.runtime/'core/training/train_release.py';file.write_bytes(file.read_bytes()+b'\n# isolated mutation\n')
        with self.assertRaisesRegex(ValueError,'runtime'):sft.verify_job(jobfile)

    def test_parent_adapter_and_receipt_mutation_fail(self):
        parent=self.parent();args=self.args(stage='frame',parent=parent);jobfile=sft.prepare(args)
        adapter=parent/'adapter_model.safetensors';original=adapter.read_bytes();adapter.write_bytes(original+b'changed')
        with self.assertRaisesRegex(ValueError,'parent changed'):sft.verify_job(jobfile)
        adapter.write_bytes(original);proof=parent/'SAYCAN_STAGE.json';proof.write_bytes(proof.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'parent changed'):sft.verify_job(jobfile)

    def test_run_name_and_positive_batch_parameters_are_validated(self):
        for overrides in [dict(run_name='../old-run'),dict(world_size=0),dict(micro_batch=0),dict(accumulation=True)]:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):sft.prepare(self.args(**overrides))

    def test_prepare_needs_no_torch_safetensors_network_or_worker(self):
        real_import=__import__
        def no_models(name,*args,**kwargs):
            if name.split('.')[0] in {'torch','safetensors','transformers','llamafactory'}:
                raise AssertionError('SFT CPU preparation must not import a model library')
            return real_import(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=no_models), \
             patch('socket.create_connection',side_effect=AssertionError('No network')), \
             patch('subprocess.run',side_effect=AssertionError('No worker')):
            jobfile=sft.prepare(self.args(stage='frame',parent=self.parent()))
            self.assertFalse(sft.verify_job(jobfile)['GPU_work'])

    def test_real_cli_default_microbatch_and_run_name_are_recorded(self):
        args=self.args(count=17);script=PUBLIC_REPO/'tools/train_sft.py'
        completed=subprocess.run([sys.executable,str(script),'prepare','--stage','image','--dataset',str(args.dataset),
            '--model',str(self.model),'--output',str(args.output),'--run-name','new-cli-study'],
            capture_output=True,text=True,check=True)
        self.assertIs(json.loads(completed.stdout)['GPU_work'],False)
        job=sft.read(args.output/'job.json');cfg=sft.read(args.output/'config.json')
        self.assertEqual(job['version'],'new-cli-study');self.assertEqual(job['global_batch'],8)
        self.assertEqual(cfg['per_device_train_batch_size'],1)
        self.assertEqual(job['world_size'],8)
        self.assertEqual(job['expected_updates'],6)
        self.assertEqual(cfg['seed'],20261004)


if __name__=='__main__':unittest.main()
