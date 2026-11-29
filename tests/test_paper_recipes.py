"""Paper SFT contract: model-specific presets, batch preservation and parent lineage.

Synthetic metadata/pixels only. No model, GPU, remote API or worker is loaded.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.training import preparation as sft

REPO=Path(__file__).resolve().parents[1]
# Release batch is unified; stage-specific learning rates follow the final experiments.
EXPECTED={
    'base': {'image':(2e-4,8),'frame':(1e-4,8)},
    'human': {'image':(2e-4,8),'frame':(1e-4,8)},
    'gemini': {'image':(2e-4,8),'frame':(1e-4,8)},
    'claude': {'image':(2e-4,8),'frame':(2e-4,8)},
    'kimi': {'image':(2e-4,8),'frame':(2e-4,8)},
}


def args(recipe='base',stage='image',**overrides):
    result=SimpleNamespace(recipe=recipe,stage=stage,world_size=None,micro_batch=None,accumulation=None,seed=None)
    for key,value in overrides.items():setattr(result,key,value)
    return result


class PaperSettings(unittest.TestCase):
    def test_all_release_route_stage_learning_rates_batches_and_seeds(self):
        for recipe,stages in EXPECTED.items():
            for stage,expected in stages.items():
                with self.subTest(recipe=recipe,stage=stage):
                    config,setting=sft.paper_settings(args(recipe,stage))
                    rate,effective=expected
                    self.assertEqual(config['learning_rate'],rate)
                    self.assertEqual((setting['world_size'],setting['micro_batch'],setting['accumulation'],setting['effective_batch']), (8,1,effective//8,effective))
                    self.assertTrue(setting['paper_batch_matches'])
                    self.assertEqual(config['seed'],20261004)
                    self.assertEqual(config['data_seed'],20261004)
                    self.assertEqual(config['num_train_epochs'],2.0)
                    self.assertEqual(config['save_total_limit'],1)
                    self.assertEqual(config['warmup_ratio'],.1)
                    self.assertEqual(config['lr_scheduler_type'],'cosine')
                    self.assertEqual(config['weight_decay'],0.)

    def test_both_stages_keep_native_language_lora_and_assistant_ce_form(self):
        expected={'lora_rank':16,'lora_alpha':32,'lora_dropout':0.,'freeze_vision_tower':True,
            'freeze_multi_modal_projector':True,'freeze_language_model':False,'lora_target':'all',
            'template':'qwen3_vl','enable_thinking':False,'train_on_prompt':False,'mask_history':False,
            'packing':False,'cutoff_len':16384,'bf16':True,'gradient_checkpointing':True,
            'optim':'adamw_torch','image_min_pixels':65536,'image_max_pixels':262144}
        for recipe in EXPECTED:
            for stage in ['image','frame']:
                config,_=sft.paper_settings(args(recipe,stage))
                self.assertEqual({key:config[key]for key in expected},expected)
                self.assertEqual(config.get('adapter_name_or_path'), '__IMAGE_PARENT__' if stage=='frame' else None)

    def test_four_gpu_adaptation_changes_physical_micro_preserves_effective_batch(self):
        for recipe in EXPECTED:
            for stage in ['image','frame']:
                config,setting=sft.paper_settings(args(recipe,stage,world_size=4))
                self.assertEqual(setting['effective_batch'],EXPECTED[recipe][stage][-1])
                self.assertTrue(setting['paper_batch_matches'])
                self.assertEqual(config['learning_rate'],EXPECTED[recipe][stage][0])

    def test_explicit_accumulation_with_auto_micro_preserves_original_batch(self):
        config,setting=sft.paper_settings(args('gemini','frame',world_size=4,accumulation=2))
        self.assertEqual(setting['micro_batch'],1)
        self.assertEqual((setting['accumulation'],setting['effective_batch']),(2,8))
        self.assertTrue(setting['paper_batch_matches'])

    def test_explicit_micro_without_accumulation_must_preserve_paper_batch(self):
        config,setting=sft.paper_settings(args('gemini','frame',world_size=2,micro_batch=4))
        self.assertEqual(setting['accumulation'],1)
        self.assertEqual(setting['effective_batch'],8)
        with self.assertRaises(ValueError):
            sft.paper_settings(args('gemini','frame',world_size=4,micro_batch=4))

    def test_nonpaper_batch_needs_explicit_dimensions_and_is_labelled(self):
        _,setting=sft.paper_settings(args('gemini','frame',world_size=4,micro_batch=4,accumulation=1))
        self.assertEqual(setting['effective_batch'],16)
        self.assertEqual(setting['reference_effective_batch'],8)
        self.assertFalse(setting['paper_batch_matches'])

    def test_impossible_or_invalid_auto_configuration_fails(self):
        for overrides in [dict(world_size=3),dict(world_size=0),dict(micro_batch=0),
                          dict(accumulation=0),dict(seed=-1),dict(seed=True)]:
            with self.subTest(overrides=overrides),self.assertRaises(ValueError):
                sft.paper_settings(args(**overrides))
        with self.assertRaises(ValueError):sft.paper_settings(args(recipe='Human351'))

    def test_registry_requires_the_exact_shipped_preset(self):
        native=sft.read
        def changed(path):
            result=native(path)
            if Path(path).name=='recipes.json':
                result=copy.deepcopy(result)
                result['recipes']['claude']['frame']['source_config_sha256']='different'
            return result
        with patch.object(sft,'read',side_effect=changed),self.assertRaisesRegex(ValueError,'preset changed'):
            sft.paper_settings(args('claude','frame'))


class PaperParentPair(unittest.TestCase):
    def setUp(self):
        from tests.test_fresh_sft import FreshSFT
        self.fixture=FreshSFT(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_same_recipe_fresh_image_parent_and_frame_prepare_match(self):
        f=self.fixture
        parent=f.parent(paper_recipe='claude')
        arguments=f.args(stage='frame',parent=parent,recipe='claude',world_size=None,micro_batch=None,accumulation=None,seed=None)
        jobfile=sft.prepare(arguments)
        job=sft.verify_job(jobfile)
        self.assertEqual(job['paper_recipe'],'claude')
        self.assertEqual(job['global_batch'],8)
        self.assertEqual(sft.read(arguments.output/'config.json')['learning_rate'],2e-4)
        self.assertEqual(job['image_parent_sha256'],sft.sha(parent/'adapter_model.safetensors'))

    def test_different_or_missing_recipe_cannot_impersonate_the_paper_parent(self):
        f=self.fixture
        for parent_recipe in ['gemini',None]:
            parent=f.parent(paper_recipe=parent_recipe)
            if parent_recipe is None:
                proof=sft.read(parent/'SAYCAN_STAGE.json');del proof['paper_recipe'];sft.write(parent/'SAYCAN_STAGE.json',proof)
            arguments=f.args(stage='frame',parent=parent,recipe='claude')
            with self.subTest(parent_recipe=parent_recipe),self.assertRaisesRegex(ValueError,'parent'):
                sft.prepare(arguments)
            self.assertFalse(arguments.output.exists())


if __name__=='__main__':unittest.main()
