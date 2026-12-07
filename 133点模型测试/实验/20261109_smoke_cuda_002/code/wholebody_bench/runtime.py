from __future__ import annotations

from importlib import metadata
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from .io_utils import EXPERIMENT

HANDLES=[]


def load_runtime():
    cache=EXPERIMENT/'.cache';cache.mkdir(exist_ok=True)
    for name in ['cuda','tmp','matplotlib']:(cache/name).mkdir(exist_ok=True)
    os.environ['CUDA_CACHE_PATH']=str(cache/'cuda');os.environ['MPLCONFIGDIR']=str(cache/'matplotlib')
    os.environ['TEMP']=str(cache/'tmp');os.environ['TMP']=str(cache/'tmp')
    if os.name=='nt' and not HANDLES:
        directories=sorted({str(p.parent) for p in (Path(sys.prefix)/'Lib/site-packages/nvidia').rglob('*.dll')})
        for directory in directories:HANDLES.append(os.add_dll_directory(directory))
        os.environ['PATH']=os.pathsep.join(directories+[os.environ.get('PATH','')])
    import onnxruntime as ort
    ort.preload_dlls(directory='')
    return ort


def environment():
    import cv2,onnx
    ort=load_runtime()
    if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider missing; CPU fallback is disabled')
    info={'python':sys.version.split()[0],'system':platform.system(),'machine':platform.machine(),
          'numpy':np.__version__,'opencv':cv2.__version__,'onnx':onnx.__version__,'onnxruntime':ort.__version__,
          'requested_device':'cuda','tf32':False,
          'packages':{d.metadata['Name']:d.version for d in metadata.distributions()
                      if d.metadata.get('Name') and (d.metadata['Name'].lower().startswith('nvidia-') or
                      d.metadata['Name'].lower() in {'numpy','opencv-python','onnx','onnxruntime-gpu','pycocotools','matplotlib','pillow','scipy'})}}
    try:
        process=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        info['gpu']=[dict(zip(['name','memory_mib','driver'],[v.strip() for v in row.split(',')])) for row in process.stdout.strip().splitlines()] if process.returncode==0 else None
    except (OSError,subprocess.TimeoutExpired):info['gpu']=None
    from onnx import helper,TensorProto
    graph=helper.make_graph([helper.make_node('Conv',['x','w'],['y'])],'real_cuda_probe',
        [helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,1,8,8])],
        [helper.make_tensor_value_info('y',TensorProto.FLOAT,[1,1,6,6])],
        [helper.make_tensor('w',TensorProto.FLOAT,[1,1,3,3],[1.]*9)])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)]);model.ir_version=8
    options=ort.SessionOptions();options.add_session_config_entry('session.disable_cpu_ep_fallback','1')
    session=ort.InferenceSession(model.SerializeToString(),sess_options=options,
             providers=[('CUDAExecutionProvider',{'use_tf32':0,'cudnn_conv_algo_search':'HEURISTIC','cudnn_conv_use_max_workspace':'0'})])
    session.disable_fallback()
    value=session.run(None,{'x':np.ones((1,1,8,8),np.float32)})[0]
    np.testing.assert_allclose(value,9.)
    if session.get_providers()[0]!='CUDAExecutionProvider':raise RuntimeError('real CUDA probe did not select CUDA')
    info['real_cuda_conv_probe']='passed'
    return info
