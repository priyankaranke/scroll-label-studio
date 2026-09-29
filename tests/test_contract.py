"""Small decisive checks for coordinate preservation, safe saves and training masks."""
import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from core import Project, Conflict, rasterize, save_png, load_json, composite, display_probability
from studio import add_crop, new_round


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/'project'
        Project.init(self.root,'test-scroll','Contract test',10,depth_spacing=20,crop_size=16)
        input_dir = Path(self.temp.name)/'input'
        input_dir.mkdir()
        y,x=np.mgrid[:32,:48]
        self.raw=(x+y*3).astype(np.uint8)
        save_png(input_dir/'07.png',self.raw)
        save_png(input_dir/'08.png',self.raw+20)
        support=np.ones((32,48),np.uint8)*255
        support[12,22]=0
        save_png(input_dir/'support.png',support)
        add_crop(argparse.Namespace(project=str(self.root),segment='segment-A',crop='roi-main',source_shape=[32,48],
            review_shape=None,xy=[16,8],raw=[str(input_dir/'07.png'),str(input_dir/'08.png')],layers=['07','08'],
            support=str(input_dir/'support.png'),all_valid=False,pre_cropped=False,raw_range=None))
        self.project=Project(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def value(self,strokes):
        value=self.project.empty('segment-A')
        value['created_at']=value['updated_at']='2026-01-01T00:00:00Z'
        value['strokes']=[dict(id=str(i),mode=m,width=2,points=[[x,y]]) for i,(m,x,y) in enumerate(strokes)]
        return value

    def test_exact_native_crop_and_depth_composite(self):
        with Image.open(self.project.raw_paths('segment-A','roi-main')[0]) as image:
            np.testing.assert_array_equal(np.array(image),self.raw[8:24,16:32])
        with Image.open(composite(self.project,'segment-A','roi-main',0,1,'max')) as image:
            np.testing.assert_array_equal(np.array(image),self.raw[8:24,16:32]+20)
        self.assertEqual(self.project.manifest()['segments'][0]['layer_spacing_microns'],20)

    def test_save_conflict_and_backup(self):
        _,revision=self.project.annotation('segment-A')
        value=self.value([('ink_draw',20,16)])
        saved=self.project.save('segment-A',value,revision)
        with self.assertRaises(Conflict):self.project.save('segment-A',value,revision)
        value['updated_at']='2026-01-02T00:00:00Z'
        self.project.save('segment-A',value,saved['annotation_sha256'])
        self.assertTrue(self.project.annotation_path('segment-A').with_suffix('.json.bak').exists())

    def test_roi_exports_unknowns_support_and_conflicts(self):
        value=self.value([('ink_draw',20,16),('verified_background_draw',20,16),('verified_background_draw',29,19),('ink_draw',22,12)])
        _,revision=self.project.annotation('segment-A')
        result=self.project.save('segment-A',value,revision)
        output=self.project.export('segment-A',result['annotation_sha256'])
        self.assertGreater(output['conflict_pixels'],0)
        folder=self.project.label_root()/'exports'/'segment-A'/'roi-main'
        images={}
        for key in ['ink','supervision','verified_background','conflicts','training_known']:
            with Image.open(folder/f'{key}.png') as image:images[key]=np.array(image)
        self.assertEqual(images['ink'][8,4],255)
        self.assertEqual(images['training_known'][8,4],0)
        self.assertEqual(images['training_known'][11,13],255)
        self.assertEqual(images['ink'][11,13],0)
        self.assertEqual(images['training_known'][0,0],0)
        self.assertEqual(images['ink'][4,6],0)
        dataset=load_json(folder.parent/'dataset.json')
        self.assertEqual(dataset['segments'][0]['crop_xywh'],[16,8,16,16])
        value['updated_at']='2026-01-02T00:00:00Z'
        self.project.save('segment-A',value,result['annotation_sha256'])
        self.assertFalse((folder.parent/'dataset.json').exists())

    def test_layer_erase_is_independent(self):
        value=self.value([('ink_draw',20,16),('supervision_draw',20,16),('ink_erase',20,16)])
        masks=rasterize(value,[16,8,16,16])
        self.assertEqual(masks['ink'][8,4],0)
        self.assertEqual(masks['supervision'][8,4],255)

    def test_geometry_and_nonfinite_strokes_rejected(self):
        value=self.value([('ink_draw',20,16)])
        value['source_shape_hw']=[33,48]
        with self.assertRaises(ValueError):self.project.validate_annotation(value,'segment-A')
        value['source_shape_hw']=[32,48]
        value['strokes'][0]['points']=[[float('nan'),16]]
        with self.assertRaises(ValueError):self.project.validate_annotation(value,'segment-A')

    def test_prediction_encoding_is_explicit(self):
        np.testing.assert_array_equal(display_probability(np.array([[0,0.5,1]]),'float01'),[[0,128,255]])
        with self.assertRaises(ValueError):display_probability(np.array([[0,2.0]]),'float01')

    def test_round_isolation_and_carry_forward(self):
        _,revision=self.project.annotation('segment-A')
        self.project.save('segment-A',self.value([('ink_draw',20,16)]),revision)
        old=self.project.annotation_path('segment-A').read_bytes()
        new_round(argparse.Namespace(project=str(self.root),label_set='round-01',carry_labels=True,prediction=None))
        updated=Project(self.root)
        self.assertEqual(updated.annotation_path('segment-A').read_bytes(),old)
        self.assertEqual((self.root/'labels/round-00/annotations/segment-A.json').read_bytes(),old)


if __name__=='__main__':unittest.main()
