"""Read small official metadata only; never request model weights."""
import ast
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def get(url):
    with opener.open(urllib.request.Request(url,headers={'User-Agent':'pose-benchmark-source-check'}),timeout=45) as response:
        raw=response.read(3*1024**2+1)
    if len(raw)>3*1024**2:raise ValueError('Metadata size limit exceeded')
    return raw
def js(url):return json.loads(get(url))
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

result={'date':'2026-11-12','weights_downloaded':False}
for name,version in [('transformers','5.12.0'),('accelerate',None),('huggingface-hub',None),('safetensors',None)]:
    item=js('https://pypi.org/pypi/'+name+('/'+version if version else '')+'/json')['info']
    result[name]={'version':item['version'],'requires_python':item['requires_python'],'requires_dist':item['requires_dist']}
model=js('https://huggingface.co/api/models/facebook/sapiens2-pose-5b?blobs=true')
result['model_revision']=model['sha']
result['model_files']=[{'name':v['rfilename'],'size':v.get('size'),'lfs':v.get('lfs')} for v in model['siblings'] if v['rfilename'] in {'config.json','preprocessor_config.json','model.safetensors'}]
for name in ['config.json','preprocessor_config.json']:
    raw=get('https://huggingface.co/facebook/sapiens2-pose-5b/resolve/'+model['sha']+'/'+name)
    config=json.loads(raw)
    save(ROOT/'文档'/('hf_'+name),config)
    print(name, json.dumps({k:v for k,v in config.items() if k!='id2label' and k!='label2id'},ensure_ascii=False))
    result[name+'_sha256']=hashlib.sha256(raw).hexdigest()
# Extract the public keypoint definition as data, never execute downloaded Python.
commit=js('https://api.github.com/repos/facebookresearch/sapiens2/commits/main')['sha']
schema_raw=get('https://raw.githubusercontent.com/facebookresearch/sapiens2/'+commit+'/sapiens/pose/configs/_base_/keypoints308.py')
def literal(node):
    if isinstance(node,ast.Constant):return node.value
    if isinstance(node,(ast.List,ast.Tuple)):return [literal(v) for v in node.elts]
    if isinstance(node,ast.Dict):return {literal(k):literal(v) for k,v in zip(node.keys,node.values)}
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict' and not node.args:
        return {k.arg:literal(k.value) for k in node.keywords}
    raise ValueError('Unsupported upstream data expression')
for node in ast.parse(schema_raw.decode('utf-8')).body:
    if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='dataset_info' for t in node.targets):
        fields={k.arg:k.value for k in node.value.keywords}
        assert literal(fields['remove_teeth']) is True
        declared=literal(fields['keypoint_info'])
        retained=[p for i,p in sorted(declared.items()) if not p['name'].startswith('teeth_')]
        schema={'date':'2026-11-12','source_commit':commit,'source_sha256':hashlib.sha256(schema_raw).hexdigest(),
                'keypoints':[{'index':i,'name':p['name'],'swap':p.get('swap','')} for i,p in enumerate(retained)]}
        assert len(schema['keypoints'])==308
        save(ROOT/'文档/model_keypoints308.json',schema)
        result['schema_source_commit']=commit
entries=js('https://api.github.com/repos/huggingface/transformers/contents/src/transformers/models/sapiens2?ref=v5.12.0')
result['transformers_source_files']=[{'name':v['name'],'blob':v['sha']} for v in entries]
for entry in entries:
    if not entry['name'].endswith('.py') or not any(x in entry['name'] for x in ['image_processing','modeling_sapiens2']):continue
    source=get(entry['download_url']).decode('utf-8');tree=ast.parse(source)
    print('SOURCE',entry['name'])
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in {'post_process_pose_estimation','preprocess','_preprocess','_preprocess_image','forward'}:
            rendered=ast.unparse(node)
            print(rendered[:19000 if node.name=='post_process_pose_estimation' else 3500])
save(ROOT/'验收记录/upstream_metadata.json',result)
print('METADATA',json.dumps({k:v for k,v in result.items() if k not in ['transformers_source_files','transformers','accelerate','huggingface-hub','safetensors']},ensure_ascii=False))
