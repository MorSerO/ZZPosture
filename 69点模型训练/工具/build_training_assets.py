"""Package only small source/schema assets; never copy trained weights or images."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent;TRAIN=ROOT/'训练程序'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
def main():
    schema=TRAIN/'schemas';schema.mkdir(exist_ok=True)
    save(schema/'target69.json',read(ROOT/'配置/target69_training_schema.json'))
    current_plan=ROOT/'配置/teacher_plan_v0.2.json'
    save(schema/'teacher_plan.json',read(current_plan if current_plan.exists() else ROOT/'配置/teacher_plan_v0.1.json'))
    (TRAIN/'code/pose69train/backbone.py').write_bytes((ROOT/'结构原型/custom_pose69.py').read_bytes())
    native=(PROJECT/'133点模型测试/实验程序/wholebody_bench/inference.py').read_text(encoding='utf-8')
    native=native[:native.index('class PoseSession:')].replace('from .io_utils import read,save','from .common import read,save').replace('from .runtime import load_runtime\n','')
    (TRAIN/'code/pose69train/teacher_codec.py').write_bytes(native.encode('utf-8'))
    teacher_ids={p[k] for p in read(schema/'teacher_plan.json')['points'] for k in ['primary_teacher','review_teacher']}
    specs={p['id']:p for p in read(PROJECT/'133点模型测试/实验程序/models.json')['models']}
    gpa={p['id']:p for p in read(PROJECT/'34点模型测试/实验程序/models.json')['models']}
    entries={}
    for mid in sorted(teacher_ids):
        if mid in specs:
            lock=read(PROJECT/'133点模型测试/模型'/mid/'asset_lock.json');spec=specs[mid]
            entries[mid]={'backend':'onnx','model_file':Path(spec['model_file']).name,'input_hw':spec['input_size_wh'][::-1],
              'spec':spec,'files':[{k:item[k] for k in ['path','bytes','sha256']} for item in lock['prepared_files']]}
        elif mid.startswith('metrabs'):
            item=gpa[mid];entries[mid]={'backend':'metrabs','input_hw':item['input_hw'],'files':item['files'],'source_url':item['official_url']}
        else:
            item=read(PROJECT/'Sapiens2教师实验/schema/model_download.json')
            entries[mid]={'backend':'sapiens2','input_hw':[1024,768],'revision':item['revision'],'repo_id':item['repo_id'],
                'files':[{'path':name,**values} for name,values in item['files'].items()]}
            for source,target in [('reference_model_config.json','sapiens_config.json'),('reference_preprocessor_config.json','sapiens_preprocessor_config.json')]:
                raw=(PROJECT/'Sapiens2教师实验/schema'/source).read_bytes().replace(b'\r',b'')
                filename='config.json' if target=='sapiens_config.json' else 'preprocessor_config.json'
                assert hashlib.sha256(raw).hexdigest()==item['files'][filename]['sha256'];(schema/target).write_bytes(raw)
    save(schema/'teacher_assets.json',{'teachers':entries,'weights_included':False})
    coco=set(read(PROJECT/'133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001/sample_manifest.json')['image_ids'])
    old=read(PROJECT/'17点模型测试/pose_benchmark/samples/coco_1000_seed20261030.json')
    coco.update(old.get('image_ids',[]))
    gpa_ids=[p['image_id'] for p in read(PROJECT/'34点模型测试/数据/GPA/subsets/gpa_cropped_test_1000_20261108_001/sample_manifest.json')['items']]
    save(schema/'reserved_eval_ids.json',{'coco_image_ids':sorted(coco),'gpa_image_ids':gpa_ids})
    config={'workspace':'work','workspace_limit_gib':40,'minimum_free_gib':2,'image_cache_gib':6,'teacher_cache_gib':24,'feature_cache_gib':4,
      'max_image_mebibytes':32,'seed':20261113,'cpu_threads':4,'image_workers':4,'log_every_steps':10,'save_every_steps':200,
      'validation_samples':1024,'quality_batch':128,'quality_tolerance':.05,'coverage_target':.95,'calibration_min_reference':100,
      'pseudo_weight':.3,'pseudo_disagreement_norm':.05,'use_review_gating':True,
      'models':{'flash':{'batch_size':8,'grad_accum':8,'eval_batch':8,'checkpointing':False,'optimizer':'adamw'},
                'max':{'batch_size':1,'grad_accum':64,'eval_batch':1,'checkpointing':True,'optimizer':'cpu-adam'}},
      'stages':{'pretrain':{'epochs':50,'lr':1.5e-4,'weight_decay':.05},'warmup':{'epochs':5,'lr':1e-4,'weight_decay':.05},
                'distill':{'epochs':30,'lr':1e-4,'weight_decay':.05},'finetune':{'epochs':20,'lr':5e-5,'weight_decay':.05},
                'quality':{'epochs':30,'lr':1e-3,'weight_decay':.01}}}
    if not (TRAIN/'config.json').exists():save(TRAIN/'config.json',config)
    save(schema/'default_config.json',config)
    print('Prepared portable schemas and pinned teacher inventories; no weights/images copied.')
if __name__=='__main__':main()
