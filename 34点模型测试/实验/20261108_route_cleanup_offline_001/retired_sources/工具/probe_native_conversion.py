"""Inspect the actual SavedModel crop graph for native inference conversion."""
import os
from pathlib import Path
import json
import sys
from collections import Counter

root=Path(__file__).resolve().parents[1]
cache=root/'.cache'
for key in ['TEMP','TMP','TMPDIR']:
    os.environ[key]=str(cache/'tmp')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

print('Loading S256 for conversion probe',flush=True)
model=tf.saved_model.load(str(root/'模型/tensorflow/metrabs-s-256'))
print('Loaded',flush=True)
@tf.function(input_signature=[tf.TensorSpec([1,256,256,3],tf.float16,name='crop'),
                             tf.TensorSpec([1,3,3],tf.float32,name='intrinsics')])
def crop(image,intrinsics):
    return model.crop_model.predict_multi(image,intrinsics)
frozen=convert_variables_to_constants_v2(crop.get_concrete_function(),lower_control_flow=False,aggressive_inlining=True)
graph=frozen.graph.as_graph_def(add_shapes=True)
counts=Counter(n.op for n in graph.node)
conv=[n for n in graph.node if n.op=='Conv2D']
print(json.dumps({'nodes':len(graph.node),'functions':len(graph.library.function),
                 'conv_count':len(conv),'ops':dict(counts),
                 'inputs':[v.name for v in frozen.inputs],'outputs':[v.name for v in frozen.outputs],
                 'last_convs':[(n.name,list(n.input)) for n in conv[-3:]]},indent=2),flush=True)
out=root/'.cache'/('native-conversion-probe-'+(sys.argv[1] if len(sys.argv)>1 else 'initial'))
out.mkdir(exist_ok=True)
(out/'crop_frozen.pb').write_bytes(graph.SerializeToString())
(out/'graph_info.json').write_text(json.dumps({'inputs':[v.name for v in frozen.inputs],
         'outputs':[v.name for v in frozen.outputs], 'last_conv':conv[-1].name if conv else None},indent=2)+'\n',encoding='utf-8')
print('Graph probe saved',flush=True)
