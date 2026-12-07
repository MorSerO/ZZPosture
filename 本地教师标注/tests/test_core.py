from __future__ import annotations
import hashlib,io,json,os,sqlite3,sys,tempfile,threading,unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import save,digest
from pose69train.storage import Budget,ImageStore,atomic_file
from pose69train.data import Index,transform,mapped_reference
from pose69train.models import build_model,MAE,CPUAdamW
from pose69train.losses import decode,quality_loss,pose_loss
from pose69train.calibration import fit_radii,fit_temperatures

class Tests(unittest.TestCase):
    def setUp(self):
        temp=ROOT.parent/'.cache/unit';temp.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=temp);self.path=Path(self.tmp.name)
        self.config=json.loads((ROOT/'config.json').read_text(encoding='utf-8'));self.config['workspace']=str(self.path/'work')
        Path(self.config['workspace']).mkdir();self.config.update(workspace_limit_gib=.03,minimum_free_gib=0,image_cache_gib=.01)
    def tearDown(self):
        __import__('gc').collect()
        assert self.path.resolve().is_relative_to((ROOT.parent/'.cache/unit').resolve());self.tmp.cleanup()
    def test_common_family_full_meta_and_parameter_count(self):
        counts={}
        with torch.device('meta'):
            for name,hw in [('flash',(384,288)),('max',(1024,768))]:
                model=build_model(name);out=model(torch.empty(1,3,*hw));counts[name]=sum(p.numel() for p in model.parameters())
                self.assertEqual(out['heatmaps'].shape,(1,69,hw[0]//4,hw[1]//4));self.assertEqual(out['error_q95_norm'].shape,(1,69))
        self.assertEqual(counts,{'flash':59925491,'max':1201361907})
    def test_rectangular_mae_visible_tokens_and_backward(self):
        torch.set_num_threads(2);model=build_model('flash',True);mae=MAE(model,True)
        shapes=[];hook=model.blocks[0].register_forward_pre_hook(lambda _,args:shapes.append(args[0].shape[1]))
        loss=mae(torch.randn(2,3,64,48));loss.backward();hook.remove()
        self.assertEqual(shapes,[3]);self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(model.patch_embedding.weight.grad)
        self.assertIsNone(model.pose_groups[0].weight.grad)
    def test_affine_center_flip_and_inverse(self):
        points=np.tile([30.,40.],(69,1));mask=np.ones(69,bool);im=Image.new('RGB',(80,100))
        _,p,_,matrix,_=transform(im,[10,10,40,60],[64,48],points,mask)
        original=np.c_[p,np.ones(69)]@np.linalg.inv(matrix).T
        np.testing.assert_allclose(original[:,:2],points,atol=1e-4)
    def test_manual_heatmap_offset_decoder(self):
        heat=torch.zeros(1,69,8,6);heat[:,:,3,2]=1
        offset=torch.zeros(1,69,2,8,6);offset[:,:,0,3,2]=.25;offset[:,:,1,3,2]=-.25
        matrix=torch.eye(3)[None];xy,_=decode({'heatmaps':heat,'offsets':offset},[32,24],matrix)
        expected=torch.tensor([2.25*23/5,2.75*31/7]);torch.testing.assert_close(xy[0,0],expected)
    def test_missing_reference_has_zero_loss_gradient(self):
        heat=torch.randn(1,69,8,6,requires_grad=True);offset=torch.zeros(1,69,2,8,6,requires_grad=True)
        weights=torch.zeros(1,69);weights[0,0]=1
        loss=pose_loss({'heatmaps':heat,'offsets':offset},{'points':torch.ones(1,69,2)*10,'weights':weights},[32,24]);loss.backward()
        self.assertEqual(float(heat.grad[0,1:].abs().sum()),0)
    def test_quality_reference_mask_and_quantile_order(self):
        model=build_model('flash',True);out=model.quality(torch.randn(2,69,32));mask=torch.zeros(2,69);mask[:,0]=1
        self.assertTrue(torch.all(out['error_q95_norm']>=out['error_q50_norm']))
        loss=quality_loss(out,torch.ones(2,69)*.01,mask,.05);self.assertTrue(torch.isfinite(loss))
    def test_cpu_adam_matches_native_update_and_resume(self):
        a=torch.nn.Linear(3,2);b=torch.nn.Linear(3,2);b.load_state_dict(a.state_dict())
        native=torch.optim.AdamW(a.parameters(),lr=.001,weight_decay=.01,foreach=False);offload=CPUAdamW(b.parameters(),.001,.01)
        x=torch.ones(2,3)
        for _ in range(2):
            native.zero_grad();offload.zero_grad();a(x).sum().backward();b(x).sum().backward();native.step();offload.step()
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q)
        state=offload.state_dict();restored=CPUAdamW(b.parameters(),.001,.01);restored.load_state_dict(state)
        self.assertEqual(len(restored.optimizer.state),2)
    def test_group_role_leakage_rejected(self):
        p=self.path/'rows.jsonl';base={'sample_id':'a','image_key':'same','group_id':'g','role':'train','image_uri':'unused',
          'bbox':[0,0,10,10],'keypoints':[[0,0]]*69,'reference_mask':[False]*69}
        p.write_text(json.dumps(base)+'\n'+json.dumps({**base,'sample_id':'b','role':'test'})+'\n')
        with self.assertRaisesRegex(ValueError,'cross'):Index(self.config).build([p])
    def test_heldout_coco_id_rejected(self):
        held=json.loads((ROOT/'schemas/reserved_eval_ids.json').read_text())['coco_image_ids'][0]
        p=self.path/'rows.jsonl';p.write_text(json.dumps({'sample_id':'x','image_key':'x','group_id':'g','role':'train','source_family':'coco2017','image_id':held})+'\n')
        with self.assertRaisesRegex(ValueError,'reserved'):Index(self.config).build([p])
    def test_disk_cap_evicts_only_cache_preserves_artifact(self):
        b=Budget(self.config);artifact=Path(self.config['workspace'])/'keep.safetensors';artifact.write_bytes(b'important')
        for i in range(3):
            path=b.cache/f'{i}.bin';b.reserve_cache(str(i),path,'image',4*1024**2);path.write_bytes(b'x'*(4*1024**2));b.touch(str(i))
        self.assertLessEqual(b.usage()['cache_reserved_bytes'],int(self.config['image_cache_gib']*1024**3));self.assertEqual(artifact.read_bytes(),b'important')
    def test_atomic_quota_failure_keeps_previous_checkpoint(self):
        b=Budget(self.config);path=Path(self.config['workspace'])/'last.pt';path.write_bytes(b'old')
        with self.assertRaises(RuntimeError):atomic_file(b,path,100*1024**2,lambda p:p.write_bytes(b'new'))
        self.assertEqual(path.read_bytes(),b'old')
    def test_model_hardlink_is_counted_once(self):
        budget=Budget(self.config);before=budget.noncache_bytes();a=Path(self.config['workspace'])/'best.safetensors';b=a.with_name('export.safetensors')
        a.write_bytes(b'synthetic weights');os.link(a,b)
        self.assertEqual(budget.noncache_bytes()-before,a.stat().st_size)
    def test_metadata_scrubbing_keeps_decoded_pixels(self):
        from pose69train.storage import scrub_image
        image=Image.new('RGB',(20,20),'red');raw=io.BytesIO();exif=Image.Exif();exif[270]='discarded example metadata';image.save(raw,format='JPEG',exif=exif)
        prepared=scrub_image(raw.getvalue())
        with Image.open(io.BytesIO(raw.getvalue())) as a,Image.open(io.BytesIO(prepared)) as b:
            np.testing.assert_array_equal(np.asarray(a),np.asarray(b));self.assertFalse(b.getexif())
    def test_finite_sample_radius_insufficient_and_order_statistic(self):
        e=np.tile(np.arange(1,21)[:,None],(1,69));mask=np.ones_like(e,bool)
        fit=fit_radii(e,np.ones_like(e),mask,.95,2);self.assertEqual(fit[0]['multiplier'],20)
        fit=fit_radii(e[:2],np.ones_like(e[:2]),mask[:2],.95,2);self.assertIsNone(fit[0]['multiplier'])
    def test_probability_temperature_fitting_is_finite(self):
        values=np.ones((20,69))*2;error=np.ones((20,69))*.1;mask=np.ones((20,69),bool)
        fits=fit_temperatures(values,error,mask,.05,2)
        self.assertTrue(all(v['temperature']>0 for v in fits.values()))

if __name__=='__main__':unittest.main()
