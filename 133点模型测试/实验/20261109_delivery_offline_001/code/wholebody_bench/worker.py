"""One model per process; no prediction or confidence-based sample deletion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import traceback

import cv2
import numpy as np
from .io_utils import EXPERIMENT,read,save,sha,csv_write,clean_line,seal
from .data_metrics import Dataset,Metrics
from .inference import PoseSession,prepare_input,decode,crop_transform
from .ap_metrics import make_prediction,evaluate


def event(kind,**values):print(json.dumps({'event':kind,**values},ensure_ascii=False),flush=True)


def image_read(path):
    value=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if value is None:raise ValueError('cannot decode selected image')
    return value


def overlay(image,person,xy,path):
    image=image.copy()
    for x,y in person.reference[person.mask]:cv2.circle(image,(round(x),round(y)),3,(100,220,50),-1)
    for x,y in xy:cv2.circle(image,(round(float(x)),round(float(y))),2,(0,140,255),-1)
    ok,value=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:raise ValueError('overlay encoding failed')
    value.tofile(path)


def run(config,spec,output):
    output.mkdir(parents=True,exist_ok=False);started=perf_counter()
    save(output/'status.json',{'state':'running','model_id':spec['id']})
    cv2.setNumThreads(1)
    event('stage',model=spec['id'],name='validating_dataset')
    t=perf_counter();data=Dataset(config['dataset'],verify=True)
    image_ids=data.select(config['images']);expected=data.expected(image_ids)
    if [p.annotation_id for p in expected]!=config['annotation_ids'] or data.fingerprint!=config['dataset_fingerprint']:
        raise ValueError('worker dataset or selection differs from controller')
    data_seconds=perf_counter()-t
    event('stage',model=spec['id'],name='loading_model')
    t=perf_counter();pose=PoseSession(EXPERIMENT/spec['model_file'],spec,output/'profile',config['threads'])
    load_seconds=perf_counter()-t
    try:
        first=expected[0];img=image_read(data.image_path(first.image_id))
        tensor,matrix,center,scale=prepare_input(img,first.bbox,spec)
        event('stage',model=spec['id'],name='gpu_model_probe')
        t=perf_counter();raw=pose.execute(tensor);probe_seconds=perf_counter()-t
        xy,scores=decode(raw,spec,center,scale)
        provider=pose.finish_probe()
    finally:pose.abandon_probe()
    np.savez_compressed(output/'first_sample_responses.npz',input=tensor,
                        **{f'output_{i}':array for i,array in enumerate(raw)})
    save(output/'interface.json',{'model_id':spec['id'],'input_shape':list(tensor.shape),'dtype':str(tensor.dtype),
        'output_shapes':[list(v.shape) for v in raw],'target_keypoints':133,
        'decoded_shape':list(xy.shape),'layout':'COCO-WholeBody133 publishing order',
        'first_image_id':first.image_id,'first_annotation_id':first.annotation_id,
        'crop_affine':matrix.tolist(),'center':center.tolist(),'scale':scale.tolist(),
        'effective_preprocess':spec,'provider_acceptance':provider})
    event('stage',model=spec['id'],name='warming_up',passes=config['warmup'])
    t=perf_counter()
    for _ in range(config['warmup']):pose.execute(tensor)
    warmup_seconds=perf_counter()-t
    metrics=Metrics(expected,data.parts,data.joints,data.sigmas)
    xys=[];responses=[];annotation_ids=[];im_ids=[];times=[];rows=[];ap_predictions=[]
    (output/'visualizations').mkdir()
    event('stage',model=spec['id'],name='evaluating',images=len(image_ids),persons=len(expected))
    loop_start=perf_counter();read_seconds=0;score_seconds=0
    with (output/'predictions.jsonl').open('x',encoding='utf-8') as stream:
        for image_index,image_id in enumerate(image_ids):
            t=perf_counter();image=image_read(data.image_path(image_id));read_seconds+=perf_counter()-t
            if list(image.shape[:2])!=[data.images[image_id]['height'],data.images[image_id]['width']]:
                raise ValueError('image dimensions differ from annotation')
            for person in data.by_image[image_id]:
                xy,score,timing=pose.predict(image,person.bbox)
                t=perf_counter();detail=metrics.add(person,xy);score_seconds+=perf_counter()-t
                _,center,scale=crop_transform(person.bbox,spec['input_size_wh'],spec.get('affine_udp',spec['decoder']=='heatmap'),spec['padding'])
                record={'image_id':image_id,'annotation_id':person.annotation_id,
                        'keypoints_2d':xy.tolist(),'keypoint_responses':score.tolist(),
                        'bbox_xywh':person.bbox.tolist(),'crop_center':center.tolist(),'crop_scale':scale.tolist(),**timing}
                stream.write(json.dumps(record,separators=(',',':'))+'\n');stream.flush()
                xys.append(xy);responses.append(score);annotation_ids.append(person.annotation_id);im_ids.append(image_id)
                times.append(timing);rows.append({**detail,**timing})
                ap_predictions.append(make_prediction(person,xy,score,data.parts))
                if image_index<config['visualizations'] and person.annotation_id==data.by_image[image_id][0].annotation_id:
                    overlay(image,person,xy,output/'visualizations'/f'{image_id:012d}.jpg')
            if (image_index+1)%25==0 or image_index+1==len(image_ids):
                save(output/'status.json',{'state':'running','model_id':spec['id'],'images_done':image_index+1,
                      'persons_done':len(annotation_ids),'target_persons':len(expected)})
                event('progress',model=spec['id'],images=image_index+1,total_images=len(image_ids),persons=len(annotation_ids),total_persons=len(expected))
    loop_seconds=perf_counter()-loop_start
    summary=metrics.summary()
    summary.update(model_id=spec['id'],model=spec['label'],images=len(image_ids),device='cuda',gpu_accepted=True,
                   floating_initializer_M=spec['floating_initializer_M'],input_height=spec['input_size_wh'][1],input_width=spec['input_size_wh'][0])
    for key in ['preprocess','inference','decode','total']:
        values=np.array([r[key+'_ms'] for r in times]);prefix='pose_pipeline' if key=='total' else key
        summary['mean_'+prefix+'_ms']=float(values.mean());summary['p95_'+prefix+'_ms']=float(np.percentile(values,95))
        summary['median_'+prefix+'_ms']=float(np.median(values));summary['p99_'+prefix+'_ms']=float(np.percentile(values,99))
    summary.update(pose_pipeline_persons_per_second=1000/summary['mean_pose_pipeline_ms'],
                   data_check_seconds=data_seconds,session_load_seconds=load_seconds,
                   first_execute_seconds=probe_seconds,warmup_seconds=warmup_seconds,loop_seconds=loop_seconds,
                   image_read_seconds=read_seconds,metric_seconds=score_seconds)
    np.savez_compressed(output/'predictions.npz',annotation_ids=np.array(annotation_ids),image_ids=np.array(im_ids),
       keypoints=np.stack(xys),responses=np.stack(responses),errors_px=np.stack(metrics.errors),
       normalized_errors=np.stack(metrics.normalized),valid_masks=np.stack(metrics.masks),
       **{key+'_ms':np.array([r[key+'_ms'] for r in times]) for key in ['preprocess','inference','decode','total']})
    csv_write(output/'per_instance.csv',rows);csv_write(output/'per_joint.csv',metrics.joint_rows())
    csv_write(output/'per_body_part.csv',metrics.body_rows())
    save(output/'predictions.wholebody.json',ap_predictions)
    event('stage',model=spec['id'],name='evaluating_official_ap')
    t=perf_counter();ap,log=evaluate(data.gt_for(image_ids),ap_predictions,data.parts,data.sigmas)
    summary['official_evaluation_seconds']=perf_counter()-t
    csv_write(output/'official_ap.csv',ap);(output/'official_eval.txt').write_text(log,encoding='utf-8')
    for part in ap:
        prefix='wholebody' if part['body_part_id']=='wholebody' else part['body_part_id']
        for key in ['AP_pct','AP50_pct','AP75_pct','AR_pct']:summary[prefix+'_'+key]=part[key]
    summary['worker_wall_seconds']=perf_counter()-started
    result={'state':'complete','model_id':spec['id'],'summary':summary,
            'annotation_ids':annotation_ids,'dataset_fingerprint':data.fingerprint,
            'graph_sha256':spec['graph_sha256'],'official_ap':ap}
    save(output/'result.json',result)
    save(output/'acceptance.json',{'state':'passed','data_complete':True,'gpu_model_profile':provider})
    save(output/'status.json',{'state':'complete','model_id':spec['id'],'persons':len(annotation_ids)})
    event('model_complete',model=spec['id'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:run(read(args.config),read(args.spec),args.output)
    except BaseException as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        save(args.output/'failure.json',{'state':'failed','type':type(exc).__name__,'message':clean_line(str(exc)),'partial_predictions_are_not_complete':True})
        save(args.output/'status.json',{'state':'failed','type':type(exc).__name__})
        traceback.print_exc();return 1
    finally:seal(args.output)
    return 0


if __name__=='__main__':raise SystemExit(main())
