"""Small decisive checks for coordinate preservation, safe saves and training masks."""
import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from core import Project, Conflict, rasterize, save_png, load_json, composite, display_probability, tile_readiness
from studio import add_crop, new_round, configure_v8in, add_prediction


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


class CompleteTileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/'project'
        project = Project.init(self.root, 'tile-test', 'Tile test', 8.64, crop_size=128)
        configure_v8in(argparse.Namespace(project=self.root))
        project = Project(self.root)
        project.config['segments'] = [dict(id='s', source_shape_hw=[320, 512],
            review_shape_hw=[320, 512], layer_names=['00'], crops=[dict(id='c',
            crop_xywh=[96, 48, 128, 128], papyrus_pixels=128**2)])]
        from studio import write_config
        write_config(project)
        save_png(self.root/'assets/support/s/c.png', np.full((128, 128), 255, np.uint8))
        self.project = Project(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def labels(self, size=128):
        value = self.project.empty('s')
        value['strokes'] = [dict(mode='supervision_rect_draw', width=size, points=[[96, 48]])]
        return value

    def test_square_bounds_and_exact_loader_admission(self):
        value = self.labels(64)
        masks = self.project.crop_masks(value, 's', 'c')
        self.assertEqual(np.count_nonzero(masks['training_known']), 4096)
        self.assertEqual(masks['training_known'][63, 63], 255)
        self.assertEqual(masks['training_known'][64, 64], 0)
        self.assertEqual(tile_readiness(masks)['eligible_xy'], [[0, 0]])
        value = self.labels()
        masks = self.project.crop_masks(value, 's', 'c')
        self.assertEqual(tile_readiness(masks)['eligible_xy'], [[0, 0], [48, 0], [0, 48], [48, 48]])

    def test_unknown_hole_removes_complete_tiles_and_all_labels(self):
        value = self.labels()
        value['strokes'] += [dict(mode=m, width=2, points=[[151, 103]])
                            for m in ['ink_draw', 'verified_background_draw', 'unknown_erase']]
        masks = self.project.crop_masks(value, 's', 'c')
        self.assertTrue(all(a[55, 55] == 0 for a in masks.values()))
        self.assertEqual(tile_readiness(masks)['eligible_tiles'], 0)

    def test_physical_holes_and_conflicts_cannot_be_completed_away(self):
        support = np.full((128, 128), 255, np.uint8)
        support[55, 55] = 0
        save_png(self.root/'assets/support/s/c.png', support)
        self.assertEqual(tile_readiness(self.project.crop_masks(self.labels(), 's', 'c'))['eligible_tiles'], 0)
        support[:] = 255
        save_png(self.root/'assets/support/s/c.png', support)
        value = self.labels()
        value['strokes'] += [dict(mode=m, width=2, points=[[151, 103]])
                            for m in ['ink_draw', 'verified_background_draw']]
        masks = self.project.crop_masks(value, 's', 'c')
        self.assertGreater(tile_readiness(masks)['conflict_pixels'], 0)
        self.assertEqual(tile_readiness(masks)['eligible_tiles'], 0)

    def test_export_names_revision_and_readiness_agree(self):
        _, revision = self.project.annotation('s')
        saved = self.project.save('s', self.labels(), revision)
        revision = saved['annotation_sha256']
        ready = self.project.readiness('s', 'c', revision)
        result = self.project.export('s', revision)
        self.assertEqual(result['eligible_tiles'], ready['eligible_tiles'])
        dest = self.project.label_root()/'exports/s/c'
        for a, b in [('ink', 'inklabels'), ('training_known', 'mask')]:
            self.assertEqual((dest/f'{a}.png').read_bytes(), (dest/f'{b}.png').read_bytes())
        with self.assertRaises(Conflict): self.project.readiness('s', 'c', 'stale')
        value = self.labels()
        value['strokes'][0]['points'] = [[500, 48]]
        with self.assertRaises(ValueError): self.project.validate_annotation(value, 's')

    def test_round_shortcuts_do_not_depend_on_upload_order(self):
        path = Path(self.temp.name)/'prob.png'
        save_png(path, np.zeros((128, 128), np.uint8))
        def upload(round_id):
            add_prediction(argparse.Namespace(project=self.root, segment='s', crop='c', family=None,
                round=round_id, label=None, model=f'checkpoint-round-{round_id}', shortcut=None,
                file=path, encoding='uint8', pre_cropped=True, preferred=False))
        upload(2)
        upload(1)
        upload(8)
        upload(18)
        project = Project(self.root)
        self.assertEqual([project.families[k]['shortcut'] for k in
            ['expanded9', 'studio', 'youssef-round-00', 'youssef-round-01', 'youssef-round-02', 'youssef-round-08']],
            ['1', '2', '3', '4', '5', 'Shift+1'])
        self.assertIsNone(project.families['youssef-round-18']['shortcut'])
        with self.assertRaises(ValueError): upload(1)
        _, revision = project.annotation('s')
        project.save('s', self.labels(), revision)
        new_round(argparse.Namespace(project=self.root, label_set='round-01', carry_labels=True,
                                     prediction='youssef-round-01'))
        updated = Project(self.root)
        self.assertEqual(updated.annotation('s')[0]['strokes'], self.labels()['strokes'])
        self.assertTrue((self.root/'labels/round-00/annotations/s.json').exists())


if __name__=='__main__':unittest.main()
