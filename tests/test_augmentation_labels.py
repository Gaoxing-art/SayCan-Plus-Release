"""New labels are derived from this run's actual images, nouns and boxes."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from PIL import Image
from core.augmentation.dataset import original_records, build
from core.augmentation.protocol import identity, sha


class AugmentationLabels(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image=Path(self.temp.name)/'new.png'
        Image.new('RGB',(16,16),'gray').save(self.image)
        self.ready=dict(id='new_raw_ready',task_id=1,query_id='q1',object_id='o1',frame_index=7,
            split='train',category='READY',object_name='cup',
            query_text='What can I drink from?',bbox_norm1000=[0,0,400,500],
            image_path=str(self.image),image_sha256=sha(self.image))

    def case(self):
        return dict(status='KEEP',case_id='new_case',synthetic_id='fresh_new_case',
            original_ready=copy.deepcopy(self.ready),category='ACTIONABLE',object_name='cup',
            query_text=self.ready['query_text'],final_image_path=str(self.image),
            final_image_sha256=sha(self.image),actual_bbox_norm1000=[500,100,900,800],
            visual_review={'decision':'ACCEPT'},generation={'program_pass':True})

    def test_original_labels_use_new_name_and_current_raw_bbox(self):
        rows=original_records([self.ready])
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['messages'][-1]['content'],'cup')
        self.assertEqual(json.loads(rows[1]['messages'][-1]['content']),
                         {'prediction':{'bbox':[0,0,400,500]}})
        self.assertEqual(rows[0]['images'],rows[1]['images'])

    def test_original_ready_pair_is_replaced_by_four_scene_records(self):
        base=original_records([self.ready])
        rows,audit=build([self.case()],base_records=base,
                         base_slots=[dict(self.ready,pair_sha256=identity(base))])
        self.assertEqual((len(rows),audit['new_scene_records'],audit['original_ready_pairs_removed']),(4,4,1))
        self.assertEqual(json.loads(rows[-1]['messages'][-1]['content'])['prediction']['bbox'],[500,100,900,800])

    def test_changed_generated_image_or_nonaccepted_scene_rejected(self):
        case=self.case()
        self.image.write_bytes(b'changed')
        with self.assertRaises(ValueError):build([case])
        case['status']='FAIL'
        with self.assertRaises(ValueError):build([case])

    def test_duplicate_case_and_invalid_actual_box_rejected(self):
        case=self.case()
        with self.assertRaises(ValueError):build([case,case])
        case['actual_bbox_norm1000']=[900,100,500,800]
        with self.assertRaises(ValueError):build([case])

    def bound_base(self,sources):
        rows=original_records(sources)
        return rows,[dict(copy.deepcopy(source),pair_sha256=identity(rows[2*i:2*i+2]))
                     for i,source in enumerate(sources)]

    def scene(self,case_id,source=None,box=None):
        source=source or self.ready
        case=self.case()
        case.update(case_id=case_id,synthetic_id='fresh_'+case_id,original_ready=copy.deepcopy(source),
                    object_name=source['object_name'],query_text=source['query_text'])
        if box is not None:case['actual_bbox_norm1000']=box
        return case

    def test_multiple_scenes_reuse_one_slot_remove_pair_once_and_keep_each_box(self):
        other=dict(self.ready,id='other',category='INFEASIBLE',object_id='o2',object_name='spoon')
        base,slots=self.bound_base([self.ready,other])
        first,second=self.scene('z'),self.scene('a',box=[600,200,950,900])
        second['category']='INFEASIBLE'
        rows,audit=build([first,second],base_records=base,base_slots=slots,order='case_id')
        self.assertEqual(rows[:2],base[2:])
        self.assertEqual((len(rows),audit['original_ready_pairs_removed']),(10,1))
        self.assertEqual(json.loads(rows[5]['messages'][-1]['content'])['prediction']['bbox'],second['actual_bbox_norm1000'])
        self.assertEqual(json.loads(rows[9]['messages'][-1]['content'])['prediction']['bbox'],first['actual_bbox_norm1000'])
        self.assertIn('requested category: INFEASIBLE.',rows[4]['messages'][0]['content'])
        self.assertIn('requested category: ACTIONABLE.',rows[8]['messages'][0]['content'])
        rows,_=build([first,second],base_records=base,base_slots=slots,order='manifest')
        self.assertEqual(json.loads(rows[5]['messages'][-1]['content'])['prediction']['bbox'],first['actual_bbox_norm1000'])

    def test_distinct_ready_slots_keep_their_intentions_and_preserve_unrelated_pairs(self):
        second=dict(self.ready,id='second',query_id='q2',object_id='o2',object_name='bowl',
                    query_text='What can hold soup?',bbox_norm1000=[100,100,450,550])
        unrelated=dict(self.ready,id='third',query_id='q3',category='ACTIONABLE')
        base,slots=self.bound_base([self.ready,second,unrelated])
        rows,audit=build([self.scene('a'),self.scene('b',second)],base_records=base,base_slots=slots)
        self.assertEqual(rows[:2],base[4:])
        self.assertEqual((len(rows),audit['original_ready_pairs_removed']),(10,2))
        self.assertIn(second['query_text'],rows[6]['messages'][1]['content'])
        self.assertEqual(rows[6]['messages'][-1]['content'],'bowl')
        self.assertEqual(json.loads(rows[7]['messages'][-1]['content'])['prediction']['bbox'],second['bbox_norm1000'])

    def test_pair_bindings_and_canonical_source_identity_fail_closed(self):
        base,slots=self.bound_base([self.ready])
        with self.assertRaises(ValueError):build([self.case()],base_records=base)
        altered=copy.deepcopy(base);altered[1]['messages'][-1]['content']='changed'
        with self.assertRaises(ValueError):build([self.case()],base_records=altered,base_slots=slots)
        for key,value in [('object_id','different'),('object_name','bowl'),('frame_index',8),
                          ('bbox_norm1000',[100,100,300,400]),('query_text','Different intention'),
                          ('query_id','other-slot')]:
            case=self.case();case['original_ready'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                build([case],base_records=base,base_slots=slots)
        case=self.case();case['object_name']='bowl'
        with self.assertRaises(ValueError):build([case],base_records=base,base_slots=slots)

    def test_duplicate_synthetic_identity_and_scene_only_export(self):
        first,second=self.scene('a'),self.scene('b')
        second['synthetic_id']=first['synthetic_id']
        with self.assertRaises(ValueError):build([first,second])
        rows,audit=build([first])
        self.assertEqual((len(rows),audit['original_records'],audit['original_ready_pairs_removed']),(4,0,0))
        box=[500.123456789,100.987654321,900.112233445,800.556677889]
        rows,_=build([self.scene('precise',box=box)])
        self.assertEqual(json.loads(rows[-1]['messages'][-1]['content'])['prediction']['bbox'],box)

    def test_final_image_change_and_same_metadata_wrong_ready_pixels_are_rejected(self):
        base,slots=self.bound_base([self.ready])
        final=Path(self.temp.name)/'generated.png'
        Image.new('RGB',(16,16),'blue').save(final)
        case=self.case();case.update(final_image_path=str(final),final_image_sha256=sha(final))
        build([case],base_records=base,base_slots=slots)
        Image.new('RGB',(16,16),'red').save(final)
        with self.assertRaisesRegex(ValueError,'Accepted current image'):
            build([case],base_records=base,base_slots=slots)
        case=self.case();case['original_ready'].update(image_path=str(final),image_sha256=sha(final))
        with self.assertRaisesRegex(ValueError,'pixels differ'):
            build([case],base_records=base,base_slots=slots)

    def test_actual_generated_image_and_donor_mismatch_are_rejected(self):
        case=self.case()
        generated=Path(self.temp.name)/'generated.png'
        Image.new('RGB',(16,16),'blue').save(generated)
        case.update(final_image_path=str(generated),final_image_sha256=sha(generated))
        Image.new('RGB',(16,16),'red').save(generated)
        with self.assertRaises(ValueError):build([case])
        case=self.case()
        case['donor']=dict(split='train',category='ACTIONABLE',object_name='bowl')
        with self.assertRaises(ValueError):build([case])

    def test_dynamic_replacement_budget_uses_unchanged_sft_update_calculation(self):
        from tests.test_fresh_sft import FreshSFT
        sources=[dict(self.ready,id='slot-'+str(i),query_id='q'+str(i)) for i in range(16)]
        base,slots=self.bound_base(sources)
        rows,audit=build([self.scene(str(i),sources[0]) for i in range(4)],base_records=base,base_slots=slots)
        self.assertEqual(len(rows),32-2+16)
        self.assertEqual(len(rows),len(base)-2*audit['original_ready_pairs_removed']+4*audit['accepted_scenes'])
        fixture=FreshSFT();fixture.setUp();self.addCleanup(fixture.doCleanups)
        shutil.copytree(Path(__file__).resolve().parents[1]/'configs/sft',fixture.runtime/'configs/sft',dirs_exist_ok=True)
        args=fixture.args(rows=rows,recipe='claude')
        from core.training import preparation
        job=preparation.read(preparation.prepare(args))
        self.assertEqual((job['records'],job['global_batch'],job['expected_updates']),(46,16,6))
        self.assertEqual(preparation.read(args.output/'config.json')['num_train_epochs'],2.0)


if __name__=='__main__':unittest.main()
