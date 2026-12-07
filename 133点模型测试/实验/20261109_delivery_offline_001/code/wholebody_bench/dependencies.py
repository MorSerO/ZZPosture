"""Find all missing packages before scientific imports can abort startup."""
from __future__ import annotations
from importlib import metadata,util
import sys

REQUIRED=(('numpy','numpy','1.26.4'),('opencv-python','cv2','4.11.0.86'),
          ('onnx','onnx','1.19.1'),('onnxruntime-gpu','onnxruntime','1.26.0'),
          ('pycocotools','pycocotools','2.0.11'),('matplotlib','matplotlib','3.10.3'),
          ('Pillow','PIL','13.0.0'),('nvidia-cublas-cu12',None,'12.9.2.10'),
          ('nvidia-cuda-nvrtc-cu12',None,'12.9.86'),('nvidia-cuda-runtime-cu12',None,'12.9.79'),
          ('nvidia-cudnn-cu12',None,'9.27.0.42'),('nvidia-cufft-cu12',None,'11.4.1.4'),
          ('nvidia-curand-cu12',None,'10.3.10.19'),('nvidia-nvjitlink-cu12',None,'12.9.86'))


def check():
    failures=[];rows=[]
    for package,module,expected in REQUIRED:
        try:version=metadata.version(package)
        except metadata.PackageNotFoundError:version=None
        available=module is None or util.find_spec(module) is not None
        rows.append({'package':package,'version':version,'expected':expected,'module_found':available})
        if version!=expected or not available:failures.append(package)
    print('Interpreter:',sys.executable,flush=True)
    if failures:
        for row in rows:print(row,flush=True)
        raise RuntimeError('Missing or incompatible dependencies: '+', '.join(failures)+'. Follow the local environment guide.')
    return rows


if __name__=='__main__':check()
