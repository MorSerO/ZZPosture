from __future__ import annotations
from contextlib import closing
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from sapiens2_bench.dataset import Person,reference23,Dataset
from sapiens2_bench.metrics import Metrics
from sapiens2_bench.io_utils import save,sha,seal
from sapiens2_bench.ap_metrics import prediction,evaluate
from sapiens2_bench.assets import strip_jpeg_metadata,download_model,verify_model
from sapiens2_bench.runtime import summarize_profile,gpu_check
from sapiens2_bench.worker import load_resume

class ProgramTests(unittest.TestCase):
    def setUp(self):
        folder=ROOT/'.cache/tests';folder.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=folder,prefix='case_');self.root=Path(self.temporary.name)
    def tearDown(self):
        self.assertTrue(self.root.resolve().is_relative_to((ROOT/'.cache/tests').resolve()));self.temporary.cleanup()
    def person(self):
        xy=np.array([[20+i%5*8,30+i//5*12] for i in range(23)],np.float64)
        return Person(1,2,np.array([10.,10.,100.,200.]),20000.,xy,np.ones(23,bool))
    def ground_truth(self,person):
        body=np.column_stack([person.reference[:17],np.full(17,2)]).reshape(-1).tolist()
        foot=np.column_stack([person.reference[17:],np.full(6,2)]).reshape(-1).tolist()
        return {'images':[{'id':1,'width':300,'height':300,'file_name':'fixture.jpg'}],
                'annotations':[{'id':2,'image_id':1,'category_id':1,'bbox':person.bbox.tolist(),'area':person.area,
                   'iscrowd':0,'num_keypoints':17,'keypoints':body,'foot_kpts':foot,'foot_valid':True}],
                'categories':[{'id':1,'name':'person','keypoints':['p'+str(i) for i in range(17)],'skeleton':[]}], 'info':{}}
    def test_actual_public_mapping_is_not_first_23_indices(self):
        schema=json.loads((ROOT/'schema/public23.json').read_text(encoding='utf-8'))
        native=json.loads((ROOT/'schema/keypoints308.json').read_text(encoding='utf-8'))['keypoints']
        self.assertEqual(schema['model_indices'][9],62);self.assertEqual(schema['model_indices'][10],41)
        self.assertEqual(len(set(schema['model_indices'])),23)
        for name,index in zip(schema['names'],schema['model_indices']):self.assertEqual(native[index]['name'],name)
        config=json.loads((ROOT/'schema/reference_model_config.json').read_text(encoding='utf-8'))
        flips={i:i for i in range(308)}
        for a,b in config['flip_pairs']:flips[a]=b;flips[b]=a
        lookup={p['name']:p['index'] for p in native}
        for index in schema['model_indices']:
            target=native[index]['swap'] or native[index]['name'];self.assertEqual(flips[index],lookup[target])
    def test_mask_float_visibility_and_invalid_foot(self):
        ann=self.ground_truth(self.person())['annotations'][0];ann['keypoints'][2]=0.5;ann['keypoints'][5]=0
        ann['foot_valid']=False
        xy,mask=reference23(ann)
        self.assertTrue(mask[0]);self.assertFalse(mask[1]);self.assertFalse(mask[17:].any())
        self.assertEqual(xy.shape,(23,2))
    def test_perfect_and_large_error_denominators(self):
        person=self.person();metric=Metrics([person],[str(i) for i in range(23)])
        xy=person.reference.copy();xy[0]+=[1000,0];metric.add(person,xy)
        self.assertAlmostEqual(metric.group(list(range(23)))['pck_bboxdiag_005_pct'],22/23*100)
        self.assertEqual(metric.group([0])['pck_bboxdiag_005_pct'],0)
        self.assertEqual(metric.group([1])['pck_bboxdiag_005_pct'],100)
    def test_duplicate_missing_nonfinite_predictions_rejected(self):
        person=self.person();metric=Metrics([person],[str(i) for i in range(23)])
        with self.assertRaises(ValueError):metric.complete()
        bad=person.reference.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):metric.add(person,bad)
        metric.add(person,person.reference)
        with self.assertRaises(ValueError):metric.add(person,person.reference)
    def test_perfect_body_and_foot_AP(self):
        p=self.person();schema=json.loads((ROOT/'schema/public23.json').read_text(encoding='utf-8'))
        rows,_=evaluate(self.ground_truth(p),[prediction(p,p.reference,np.ones(23))],schema['oks_sigmas'])
        for row in rows:self.assertAlmostEqual(row['AP_pct'],100,places=6)
    def test_zero_response_does_not_remove_pck_points(self):
        p=self.person();xy=p.reference.copy();xy[0]+=[1000,0]
        pred=prediction(p,xy,np.zeros(23));self.assertEqual(len(pred['keypoints']),51)
        metric=Metrics([p],[str(i) for i in range(23)]);metric.add(p,xy)
        self.assertEqual(metric.group(list(range(23)))['labelled_keypoints'],23)
    def test_jpeg_metadata_cleanup_preserves_pixels_and_orientation(self):
        array=np.arange(18*24*3,dtype=np.uint8).reshape(18,24,3);image=Image.fromarray(array)
        exif=Image.Exif();exif[274]=6;exif[315]='fixture-only'
        stream=io.BytesIO();image.save(stream,format='JPEG',exif=exif)
        raw=stream.getvalue();clean=strip_jpeg_metadata(raw)
        with Image.open(io.BytesIO(raw)) as src:expected=np.array(ImageOps.exif_transpose(src))
        with Image.open(io.BytesIO(clean)) as dst:
            self.assertEqual(dst.getexif().get(274),6);self.assertNotIn(315,dst.getexif())
            self.assertNotIn(34853,dst.getexif());actual=np.array(ImageOps.exif_transpose(dst))
        self.assertTrue(np.array_equal(actual,expected))
        with self.assertRaises(ValueError):strip_jpeg_metadata(b'invalid')
    def test_empty_or_cpu_only_GPU_profile_rejected(self):
        with self.assertRaises(RuntimeError):summarize_profile([])
        cpu=SimpleNamespace(name='aten::mm',device_time_total=0,device_type='CPU')
        with self.assertRaises(RuntimeError):summarize_profile([cpu])
        heavy=SimpleNamespace(name='aten::mm',device_time_total=4,device_type='CPU')
        kernel=SimpleNamespace(name='fixture_kernel',device_time_total=4,device_type='CUDA',time_range=SimpleNamespace(elapsed_us=lambda:4))
        self.assertEqual(summarize_profile([heavy,kernel])['state'],'passed')
    def test_CPU_cannot_be_accepted_by_GPU_check(self):
        import torch
        with patch.object(torch.cuda,'is_available',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'does not fall back'):gpu_check({'dtype':'bfloat16'})
    def test_wrong_CUDA_runtime_detected_before_loading_weights(self):
        import torch
        with patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.version,'cuda','12.6'):
            with self.assertRaisesRegex(RuntimeError,'CUDA12.8'):gpu_check({'dtype':'bfloat16'})
    def test_resume_integrity_signature_and_environment(self):
        source=self.root/'old';source.mkdir()
        environment={'python':'fixture','gpu_name':'fixture','compute_capability':[8,9],'torch_cuda':'fixture','packages':{},'dtype':'bfloat16'}
        save(source/'run.json',{'prediction_signature':'ok','environment':environment})
        (source/'predictions308.jsonl').write_text('{"annotation_id":1}\n',encoding='utf-8');seal(source)
        self.assertEqual(len(load_resume(source,'ok',environment)),1)
        with self.assertRaises(ValueError):load_resume(source,'different',environment)
        with self.assertRaises(ValueError):load_resume(source,'ok',{**environment,'dtype':'float16'})
        (source/'predictions308.jsonl').write_text('{"annotation_id":2}\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'integrity'):load_resume(source,'ok',environment)
    def test_download_allowlist_and_cached_hashes(self):
        files={'config.json':b'{}','preprocessor_config.json':b'{}','model.safetensors':b'fixture-only'}
        import hashlib
        spec={'repo_id':'fixture/model','revision':'pinned-fixture','files':{n:{'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for n,v in files.items()}}
        model=self.root/'model';calls=[]
        def download(**kwargs):
            calls.append(kwargs);Path(kwargs['local_dir'],kwargs['filename']).write_bytes(files[kwargs['filename']])
        with patch('sapiens2_bench.assets.read',return_value=spec),patch('huggingface_hub.hf_hub_download',side_effect=download):
            download_model(model,lambda _:None);download_model(model,lambda _:None)
            self.assertEqual({c['filename'] for c in calls},set(files));self.assertEqual(len(calls),3)
            self.assertTrue(all(c['revision']=='pinned-fixture' for c in calls))
            (model/'model.safetensors').write_bytes(b'changed-data')
            with self.assertRaisesRegex(ValueError,'integrity'):verify_model(model)
    def test_real_cohort_and_saved_baseline_AP_match(self):
        dataset=Dataset(ROOT/'data/cohort');self.assertEqual(len(dataset.persons),2803)
        self.assertEqual(sum(p.mask.sum() for p in dataset.persons.values()),37425)
        expected=dataset.expected(dataset.image_ids);schema=json.loads((ROOT/'schema/public23.json').read_text(encoding='utf-8'))
        with np.load(dataset.root/'baselines/rtmw-l-384.npz') as arrays:
            lookup={int(v):i for i,v in enumerate(arrays['annotation_ids'])}
            predictions=[prediction(p,arrays['keypoints'][lookup[p.annotation_id]],arrays['responses'][lookup[p.annotation_id]]) for p in expected]
        rows,_=evaluate(dataset.gt_for(dataset.image_ids),predictions,schema['oks_sigmas'])
        self.assertAlmostEqual(rows[0]['AP_pct'],81.27812815452648,places=6)
        self.assertAlmostEqual(rows[1]['AP_pct'],85.81593614522491,places=6)


class NativeAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
    def processor(self,small=False):
        from transformers import Sapiens2ImageProcessor
        config=json.loads((ROOT/'schema/reference_preprocessor_config.json').read_text(encoding='utf-8'))
        if small:config['size']={'height':64,'width':48}
        return Sapiens2ImageProcessor(**config)
    def test_native_crop_uses_real_1k_shape_and_rgb_normalization(self):
        processor=self.processor();image=Image.new('RGB',(200,300),(128,64,32))
        batch=processor(image,boxes=[[[50,75,80,120]]],return_tensors='pt')['pixel_values']
        self.assertEqual(tuple(batch.shape),(1,3,1024,768))
        expected=(np.array([128,64,32])/255-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
        self.assertTrue(np.allclose(batch[0,:,512,384].numpy(),expected,atol=1e-5))
    def test_native_udp_decode_restores_original_box_center(self):
        import torch
        processor=self.processor();y,x=torch.meshgrid(torch.arange(64),torch.arange(48),indexing='ij')
        heat=torch.exp(-((x-23.5)**2+(y-31.5)**2)/8).float()[None,None].repeat(1,308,1,1)
        item=processor.post_process_pose_estimation(SimpleNamespace(heatmaps=heat),boxes=[[[10,20,80,120]]],threshold=None)[0][0]
        self.assertEqual(tuple(item['keypoints'].shape),(308,2))
        self.assertTrue(np.allclose(item['keypoints'].numpy(),[50,80],atol=.1))
    def test_random_tiny_network_roundtrip_and_flip_API(self):
        import torch
        from transformers import Sapiens2Config,Sapiens2ForPoseEstimation
        from sapiens2_bench.inference import NativeSession
        config=Sapiens2Config(hidden_size=32,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,
             num_key_value_attention_heads=2,num_first_full_attention_layers=1,num_last_full_attention_layers=1,
             image_size=[64,48],patch_size=16,num_register_tokens=2,id2label={i:'LABEL_'+str(i) for i in range(308)},
             flip_pairs=[[1,2],[3,4]],head_config={'upsample_out_channels':[16,8],'upsample_kernel_sizes':[4,4],
             'conv_out_channels':[8],'conv_kernel_sizes':[1],'use_pixel_shuffle':False})
        model=Sapiens2ForPoseEstimation(config).eval();processor=self.processor(True)
        folder=ROOT/'.cache/tests';folder.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(dir=folder,prefix='tiny_')
        try:
            model.save_pretrained(temporary.name)
            restored=Sapiens2ForPoseEstimation.from_pretrained(temporary.name,local_files_only=True,use_safetensors=True,
                 dtype=torch.float32,device_map={'':'cpu'},attn_implementation='sdpa').eval()
            session=NativeSession(restored,processor,torch,{'flip':True,'sdpa_fused_only':True})
            with patch.object(restored,'forward',wraps=restored.forward) as forward:
                xy,scores,timing,raw=session.infer(Image.new('RGB',(160,200),(120,80,60)),[20,30,80,120],True)
                self.assertEqual(forward.call_count,2);self.assertIsNotNone(forward.call_args_list[1].kwargs['flip_pairs'])
            self.assertEqual(xy.shape,(308,2));self.assertEqual(scores.shape,(308,));self.assertTrue(np.isfinite(xy).all())
            self.assertEqual(set(raw),{'original','flipped_aligned'});self.assertIsNone(timing['cuda_forward_ms'])
            with self.assertRaises(RuntimeError):session.probe(Image.new('RGB',(160,200)),[20,30,80,120])
        finally:
            self.assertTrue(Path(temporary.name).resolve().is_relative_to(folder.resolve()));temporary.cleanup()


if __name__=='__main__':unittest.main()
