import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import unittest

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval as BodyEvaluator

from wholebody_bench.io_utils import EXPERIMENT, PROGRAM, read, sha
from wholebody_bench.data_metrics import Dataset, Metrics, Person
from wholebody_bench.inference import crop_transform, decode, inspect_profile, prepare_input
from wholebody_bench.ap_metrics import make_prediction, evaluate, TYPES
from wholebody_bench.official_cocoeval import COCOeval

SCHEMA=read(EXPERIMENT/'文档/coco_wholebody133_点位定义.json')
PARTS=SCHEMA['parts'];JOINTS=SCHEMA['keypoints']
SIGMAS=np.array([r['oks_sigma'] for r in JOINTS])


def person(identifier=1,mask=None):
    xy=np.column_stack([20+np.arange(133)%10,30+np.arange(133)//10]).astype(float)
    return Person(1,identifier,np.array([10.,20.,60.,80.]),4800.,xy,
                  np.ones(133,bool) if mask is None else np.asarray(mask,bool))


def annotation(p,crowd=False):
    triples=np.column_stack([p.reference,p.mask.astype(float)*2])
    ann={'id':p.annotation_id,'image_id':p.image_id,'category_id':1,'iscrowd':int(crowd),
         'bbox':p.bbox.tolist(),'area':p.area,'num_keypoints':int(p.mask[:17].sum())}
    for group in PARTS:
        ann[group['annotation_field']]=triples[group['start']:group['end_exclusive']].ravel().tolist()
        if group['validity_field']:ann[group['validity_field']]=bool(p.mask[group['start']:group['end_exclusive']].any())
    return ann


def gt_data(annotations):
    return {'info':{},'images':[{'id':1,'width':640,'height':480,'file_name':'sample.jpg'}],
            'categories':[{'id':1,'name':'person','keypoints':[str(i) for i in range(17)],'skeleton':[]}],
            'annotations':annotations}


def evaluated(evaluator_class,gt,predictions,iou_type,**kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        base=COCO();base.dataset=copy.deepcopy(gt);base.createIndex()
        detected=base.loadRes(copy.deepcopy(predictions))
        evaluator=evaluator_class(base,detected,iou_type,**kwargs)
        evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
    return evaluator


class ScoringTests(unittest.TestCase):
    def test_reference_mask_and_point_micro_average(self):
        p=person(mask=np.arange(133)<2)
        second=person(2,mask=np.arange(133)<1)
        metrics=Metrics([p,second],PARTS,JOINTS,SIGMAS)
        prediction=p.reference.copy();prediction[1,0]+=11
        prediction[2:]+=10000
        metrics.add(p,prediction);metrics.add(second,second.reference)
        result=metrics.summary()
        self.assertEqual(result['labelled_keypoints'],3)
        self.assertAlmostEqual(result['pck_bboxdiag_005_pct'],200/3)
        self.assertAlmostEqual(result['mean_error_px'],11/3)
        self.assertAlmostEqual(result['normalized_mean_error'],.11/3)
        self.assertIsNone(next(r for r in metrics.body_rows() if r['body_part_id']=='face')['mean_error_px'])

    def test_missing_duplicate_or_nonfinite_prediction_fails(self):
        p=person();metrics=Metrics([p,person(2)],PARTS,JOINTS,SIGMAS)
        with self.assertRaises(ValueError):metrics.summary()
        metrics.add(p,p.reference)
        with self.assertRaises(ValueError):metrics.add(p,p.reference)
        with self.assertRaises(ValueError):metrics.add(person(2),np.full((133,2),np.nan))
        with self.assertRaises(ValueError):metrics.summary()

    def test_low_prediction_response_does_not_mask_hard_points(self):
        p=person();xy=p.reference+50
        prediction=make_prediction(p,xy,np.full(133,-1.),PARTS)
        metrics=Metrics([p],PARTS,JOINTS,SIGMAS);metrics.add(p,xy)
        self.assertEqual(metrics.summary()['labelled_keypoints'],133)
        self.assertEqual(metrics.summary()['pck_bboxdiag_010_pct'],0)
        self.assertEqual(prediction['wholebody_score'],0)

    def test_sealed_dataset_counts_and_float_visibility(self):
        root=EXPERIMENT/'数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001'
        data=Dataset(root,verify=False)
        self.assertEqual(len(data.persons),2803)
        self.assertEqual(sum(int(p.mask.sum()) for p in data.persons.values()),139400)
        self.assertEqual(data.validity_conflicts,0)
        count=[sum(int(p.mask[g['start']:g['end_exclusive']].sum()) for p in data.persons.values()) for g in PARTS]
        self.assertEqual(count,[31240,6185,63205,17968,20802])
        self.assertTrue(any(0<v<1 for a in data.raw['annotations'] for g in PARTS for v in a[g['annotation_field']][2::3]))


class GeometryTests(unittest.TestCase):
    def spec(self,decoder):
        return {'decoder':decoder,'input_size_wh':[192,256],'padding':1.25,'color':'rgb',
                'mean':[123.675,116.28,103.53],'std':[58.395,57.12,57.375],
                'simcc_split_ratio':2.,'dark_kernel':11}

    def test_normal_and_udp_affine_centers_and_inverse(self):
        box=[7.,19.,80.,110.]
        for udp in [False,True]:
            matrix,center,scale=crop_transform(box,[192,256],udp)
            target=(np.array([192,256])-(1 if udp else 0))/2
            np.testing.assert_allclose(matrix[:,:2]@center+matrix[:,2],target,atol=2e-5)
            back=cv2.invertAffineTransform(matrix)
            np.testing.assert_allclose(back[:,:2]@target+back[:,2],center,atol=2e-5)
            self.assertAlmostEqual(scale[0]/scale[1],192/256,places=6)

    def test_simcc133_known_peak_to_original_coordinate(self):
        spec=self.spec('simcc');_,center,scale=crop_transform([10,20,90,100],[192,256])
        x=np.zeros((1,133,384),np.float32);y=np.zeros((1,133,512),np.float32)
        x[:,:,100]=2.;y[:,:,180]=3.
        xy,score=decode([x,y],spec,center,scale)
        expected=np.array([50/192,90/256])*scale+center-scale/2
        np.testing.assert_allclose(xy,np.tile(expected,(133,1)),atol=1e-5)
        np.testing.assert_array_equal(score,np.full(133,2.))

    def test_udp_dark_subpixel_gaussian_to_original_coordinate(self):
        spec=self.spec('heatmap');_,center,scale=crop_transform([10,20,90,100],[192,256],True)
        yy,xx=np.mgrid[:64,:48];peak=np.array([20.3,29.7])
        gaussian=np.exp(-((xx-peak[0])**2+(yy-peak[1])**2)/(2*2.**2)).astype(np.float32)
        xy,_=decode([np.tile(gaussian,(1,133,1,1))],spec,center,scale)
        expected=peak/np.array([47,63])*scale+center-scale/2
        np.testing.assert_allclose(xy,np.tile(expected,(133,1)),atol=.05)

    def test_rgb_and_normalization_follow_export(self):
        spec=self.spec('simcc');image=np.tile(np.array([10,20,30],np.uint8),(256,192,1))
        tensor,*_=prepare_input(image,[0,0,192,256],spec)
        expected=(np.array([30,20,10])-spec['mean'])/spec['std']
        np.testing.assert_allclose(tensor[0,:,128,96],expected,atol=1e-6)
        self.assertEqual(tensor.shape,(1,3,256,192));self.assertEqual(tensor.dtype,np.float32)

    def test_wholebody_standard_decoder_matches_mmpose_reference(self):
        path=Path(__file__).parent/'reference_evaluation/mmpose_heatmap_reference.py'
        module_spec=importlib.util.spec_from_file_location('mmpose_reference',path)
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        spec=self.spec('heatmap_standard');spec['affine_udp']=False
        _,center,scale=crop_transform([10,20,90,100],[192,256],False)
        rng=np.random.default_rng(133);yy,xx=np.mgrid[:64,:48]
        peaks=rng.uniform([3,3],[44,60],(133,2))
        heatmaps=np.stack([np.exp(-((xx-p[0])**2+(yy-p[1])**2)/8) for p in peaks])[None].astype(np.float32)
        heatmaps[0,0]=0
        reference,confidence=module.keypoints_from_heatmaps(heatmaps.copy(),center[None],scale[None]/200.,
                    post_process='default',unbiased=False,use_udp=False)
        actual,scores=decode([heatmaps],spec,center,scale)
        np.testing.assert_allclose(actual,reference[0],atol=3e-5)
        np.testing.assert_allclose(scores,confidence[0,:,0],atol=0,rtol=0)
        catalog=read(EXPERIMENT/'实验程序/models.json')
        for row in catalog['models']:
            if row['id'].startswith('vitpose'):
                self.assertFalse(row['affine_udp'])
                self.assertEqual(row['decoder'],'heatmap_standard')
                self.assertEqual(sha(PROGRAM/row['head_config_file']),row['head_config_sha256'])


class GPUAcceptanceTests(unittest.TestCase):
    def test_empty_or_cpu_heavy_evidence_cannot_pass(self):
        self.assertEqual(inspect_profile([])['state'],'failed')
        gpu={'name':'gpu','args':{'provider':'CUDAExecutionProvider','op_name':'MatMul'}}
        cpu={'name':'cpu','args':{'provider':'CPUExecutionProvider','op_name':'Conv'}}
        self.assertEqual(inspect_profile([gpu,cpu])['state'],'failed')
        control={'args':{'provider':'CPUExecutionProvider','op_name':'Shape'}}
        self.assertEqual(inspect_profile([gpu,control])['state'],'passed')


class OfficialAPTests(unittest.TestCase):
    def test_perfect_predictions_all_six_ap_equal_100(self):
        p=person();gt=gt_data([annotation(p)])
        rows,_=evaluate(gt,[make_prediction(p,p.reference,np.ones(133),PARTS)],PARTS,SIGMAS)
        self.assertEqual(len(rows),6)
        for row in rows:self.assertAlmostEqual(row['AP_pct'],100.,places=9)

    def test_author_reference_precision_with_ignore_ranking_and_area(self):
        p=person();shift=person(2);shift.reference+=np.array([140,30]);shift.bbox[:2]+=[140,30]
        crowd=person(3);crowd.reference+=np.array([300,20]);crowd.bbox[:2]+=[300,20]
        empty=person(4,mask=np.zeros(133,bool))
        # A face-only reference is valid WholeBody even though num_keypoints=0.
        face_only=person(5,mask=(np.arange(133)>=23)&(np.arange(133)<91))
        face_only.reference+=np.array([30,180]);face_only.bbox[:2]+=[30,180]
        gt=gt_data([annotation(p),annotation(shift),annotation(crowd,True),annotation(empty),annotation(face_only)])
        predictions=[make_prediction(p,p.reference+np.array([1.5,-.75]),np.full(133,.7),PARTS),
                     make_prediction(shift,shift.reference+4,np.full(133,.9),PARTS),
                     make_prediction(crowd,crowd.reference,np.full(133,.8),PARTS),
                     make_prediction(face_only,face_only.reference,np.full(133,.6),PARTS),
                     make_prediction(p,p.reference+np.array([500,300]),np.full(133,.95),PARTS)]
        classes={'wholebody':'MYeval_wholebody','face':'MYeval_face','foot':'MYeval_foot','lefthand':'MYeval_lefthand'}
        for key,name in classes.items():
            with self.subTest(part=key):
                path=Path(__file__).parent/'reference_evaluation'/('myeval_'+key+'.py')
                module_spec=importlib.util.spec_from_file_location('oracle_'+key,path)
                module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
                reference=evaluated(getattr(module,name),gt,predictions,'keypoints')
                group=next((g for g in PARTS if g['id']==key),None)
                sigmas=SIGMAS if group is None else SIGMAS[group['start']:group['end_exclusive']]
                actual=evaluated(COCOeval,gt,predictions,TYPES[key],sigmas=sigmas,use_area=True)
                np.testing.assert_allclose(actual.eval['precision'],reference.eval['precision'],atol=1e-12)
                np.testing.assert_allclose(actual.eval['recall'],reference.eval['recall'],atol=1e-12)
                np.testing.assert_allclose(actual.stats,reference.stats,atol=1e-12)

    def test_common_body17_equals_standard_coco_evaluator(self):
        p=person();gt=gt_data([annotation(p)])
        predictions=[make_prediction(p,p.reference+2,np.ones(133),PARTS)]
        actual=evaluated(COCOeval,gt,predictions,TYPES['body'],sigmas=SIGMAS[:17],use_area=True)
        reference=evaluated(BodyEvaluator,gt,predictions,'keypoints')
        np.testing.assert_allclose(actual.eval['precision'],reference.eval['precision'],atol=1e-12)
        np.testing.assert_allclose(actual.stats,reference.stats,atol=1e-12)


if __name__=='__main__':unittest.main()
