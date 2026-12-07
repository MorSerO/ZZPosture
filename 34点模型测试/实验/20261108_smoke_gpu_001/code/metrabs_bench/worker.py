"""One model per process, so model memory is released before the next one."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
from PIL import Image, ImageDraw

from .data_metrics import GPADataset, MetricAccumulator
from .io_utils import read_json, save_json, write_csv
from .runtime import initialize, PoseModel

MARKER = '@@METRABS_EVENT@@'


def event(event_name, **values):
    print(MARKER+json.dumps({'event':event_name,**values},ensure_ascii=False),flush=True)


def expand_box(box, factor):
    box = np.asarray(box,dtype=np.float64).copy()
    box[:2] -= box[2:]*(factor-1.)/2.
    box[2:] *= factor
    return box


def load_rgb(sample):
    with Image.open(sample.image_path) as image:
        value = np.asarray(image.convert('RGB'),dtype=np.uint8)
    if value.shape != (sample.height,sample.width,3):
        raise ValueError('decoded image dimensions changed')
    return value


def load_decoded(sample):
    with Image.open(sample.image_path) as image:
        image.load()
        value=image.copy()
    if value.size!=(sample.width,sample.height):
        raise ValueError('decoded image dimensions changed')
    return value


def draw_overlay(sample, predicted, path):
    with Image.open(sample.image_path) as source:
        image = source.convert('RGB')
    draw = ImageDraw.Draw(image)
    for points,color in [(sample.gt2d,'#00d5a0'),(predicted,'#ff8c21')]:
        for x,y in points:
            draw.ellipse((float(x)-1.7,float(y)-1.7,float(x)+1.7,float(y)+1.7),fill=color)
    image.save(path)


def run(config, entry, output):
    output.mkdir(parents=True,exist_ok=False)
    save_json(output/'status.json',{'state':'running','model_id':entry['id']})
    started = perf_counter()
    event('stage',model=entry['id'],name='checking_input_integrity')
    check_start = perf_counter()
    dataset = GPADataset(config['dataset'],verify_hashes=True)
    all_selected = dataset.select_samples(config['images'])
    selected_ids = [s.annotation_id for s in all_selected]
    if selected_ids != config['selected_annotation_ids'] or dataset.fingerprint != config['dataset_fingerprint']:
        raise ValueError('worker input signature does not match the controller')
    data_seconds = perf_counter()-check_start
    event('stage',model=entry['id'],name='loading_tensorflow_and_convolution_probe')
    tf, environment = initialize(config['device'],config['runtime_cache'],config['threads'])
    save_json(output/'environment.json',environment)
    load_start = perf_counter()
    event('stage',model=entry['id'],name='loading_saved_model')
    event('placement_start',model=entry['id'])
    tf.debugging.set_log_device_placement(True)
    pose = PoseModel(tf,config['model_path'],entry,config['device'])
    load_seconds = perf_counter()-load_start
    save_json(output/'joint_mapping.json',{'skeleton':'gpa_34','native_names':pose.native_names,
                                          'gpa_order_from_native_indices':pose.indices.tolist(),
                                          'native_crop_resolution':pose.native_resolution})
    first = all_selected[0]
    image = load_rgb(first)
    box = expand_box(first.bbox_xywh,config['box_padding'])
    first_start = perf_counter()
    pose.predict(image,box,first.intrinsic)
    first_seconds = perf_counter()-first_start
    tf.debugging.set_log_device_placement(False)
    event('placement_end',model=entry['id'],first_execute_seconds=first_seconds)
    event('stage',model=entry['id'],name='warming_up',passes=config['warmup'])
    warmup_start = perf_counter()
    for _ in range(config['warmup']):
        pose.predict(image,box,first.intrinsic)
    warmup_seconds = perf_counter()-warmup_start
    accumulator = MetricAccumulator(expected_samples=all_selected)
    ids,annotation_ids,xy_all,xyz_all,native_xy,native_xyz,timings,read_times,pipeline_timings = [],[],[],[],[],[],[],[],[]
    prediction_path = output/'predictions.jsonl'
    (output/'visualizations').mkdir()
    event('stage',model=entry['id'],name='evaluating',images=len(all_selected))
    loop_start = perf_counter()
    with prediction_path.open('x',encoding='utf-8') as predictions:
        for index,sample in enumerate(all_selected):
            read_start = perf_counter()
            decoded = load_decoded(sample)
            read_ms = (perf_counter()-read_start)*1000.
            pipeline_start=perf_counter()
            image=np.asarray(decoded.convert('RGB'),dtype=np.uint8)
            input_box=expand_box(sample.bbox_xywh,config['box_padding'])
            inference_start = perf_counter()
            pred2d,pred3d,raw2d,raw3d = pose.predict(image,input_box,sample.intrinsic)
            latency_ms = (perf_counter()-inference_start)*1000.
            pipeline_ms=(perf_counter()-pipeline_start)*1000.
            score_start = perf_counter()
            accumulator.add(sample,pred2d,pred3d)
            score_ms = (perf_counter()-score_start)*1000.
            record = {'image_id':sample.image_id,'annotation_id':sample.annotation_id,'camera_id':sample.camera_id,
                      'poses2d_native':raw2d.tolist(),'poses3d_native':raw3d.tolist(),
                      'poses2d_gpa34':pred2d.tolist(),'poses3d_gpa34':pred3d.tolist(),
                      'pose_api_ms':latency_ms,'pose_pipeline_ms':pipeline_ms,'read_decode_ms':read_ms,'score_ms':score_ms}
            predictions.write(json.dumps(record,separators=(',',':'))+'\n')
            predictions.flush()
            ids.append(sample.image_id);annotation_ids.append(sample.annotation_id)
            xy_all.append(pred2d);xyz_all.append(pred3d);native_xy.append(raw2d);native_xyz.append(raw3d)
            timings.append(latency_ms);read_times.append(read_ms)
            pipeline_timings.append(pipeline_ms)
            if index<8:
                draw_overlay(sample,pred2d,output/'visualizations'/f'{sample.image_id}.png')
            if (index+1)%25==0 or index+1==len(all_selected):
                save_json(output/'status.json',{'state':'running','model_id':entry['id'],'completed_samples':index+1})
                event('progress',model=entry['id'],completed=index+1,total=len(all_selected))
    loop_seconds = perf_counter()-loop_start
    summary = accumulator.summary()
    summary.update(model_id=entry['id'],model=entry['label'],label=entry['label'],family='metrabs',
                   device='cuda' if config['device']=='gpu' else 'cpu',images=len(all_selected),
                   mean_inference_ms=None,p95_inference_ms=None,
                   mean_pose_pipeline_ms=float(np.mean(pipeline_timings)),
                   p95_pose_pipeline_ms=float(np.percentile(pipeline_timings,95)),
                   pose_pipeline_persons_per_second=float(1000/np.mean(pipeline_timings)),
                   mean_pose_api_ms=float(np.mean(timings)),p95_pose_api_ms=float(np.percentile(timings,95)),
                   median_pose_api_ms=float(np.median(timings)),pose_api_persons_per_second=float(1000/np.mean(timings)),
                   mean_read_decode_ms=float(np.mean(read_times)),data_check_seconds=data_seconds,
                   model_load_seconds=load_seconds,first_execute_seconds=first_seconds,warmup_seconds=warmup_seconds,
                   measured_loop_seconds=loop_seconds,worker_wall_seconds=perf_counter()-started,
                   exported_precision='original mixed precision; crop input float16; camera float32',
                   num_aug=1,box_padding=config['box_padding'])
    np.savez_compressed(output/'predictions.npz',image_ids=np.asarray(ids,dtype=np.int64),
                        annotation_ids=np.asarray(annotation_ids,dtype=np.int64),poses2d=np.stack(xy_all),
                        poses3d=np.stack(xyz_all),poses2d_native=np.stack(native_xy),poses3d_native=np.stack(native_xyz),
                        pose_api_ms=np.asarray(timings,dtype=np.float64),pose_pipeline_ms=np.asarray(pipeline_timings,dtype=np.float64))
    instance_rows=[{**row,'inference_ms':None,'total_ms':pipeline_timings[i],
                    'pose_api_ms':timings[i],'read_decode_ms':read_times[i]}
                   for i,row in enumerate(accumulator.per_instance_rows)]
    write_csv(output/'per_instance.csv',instance_rows)
    write_csv(output/'per_joint.csv',accumulator.per_joint_rows())
    write_csv(output/'per_body_part.csv',accumulator.per_body_part_rows())
    save_json(output/'result.json',{'state':'computed','model_id':entry['id'],'summary':summary,
                                   'dataset_fingerprint':dataset.fingerprint,'archive_sha256':entry['archive_sha256'],
                                   'image_ids':ids,'annotation_ids':annotation_ids})
    save_json(output/'status.json',{'state':'computed','model_id':entry['id'],'completed_samples':len(ids)})
    event('computed',model=entry['id'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--entry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        run(read_json(args.config),read_json(args.entry),args.output)
    except BaseException as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        save_json(args.output/'failure.json',{'state':'failed','error_type':type(exc).__name__,
                                             'message':str(exc),'model_result_is_complete':False})
        traceback.print_exc()
        raise SystemExit(1)


if __name__=='__main__':main()
