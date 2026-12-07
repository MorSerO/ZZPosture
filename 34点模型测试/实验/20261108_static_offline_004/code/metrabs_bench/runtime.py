from __future__ import annotations

import glob
from importlib import metadata
import os
from pathlib import Path
import platform
import site
import subprocess
import sys

import numpy as np


def initialize(device, cache, threads=4):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for child in ['cuda','keras','tmp','xdg']:
        (cache/child).mkdir(exist_ok=True)
    os.environ['CUDA_CACHE_PATH'] = str(cache/'cuda')
    os.environ['KERAS_HOME'] = str(cache/'keras')
    os.environ['TMPDIR'] = str(cache/'tmp')
    os.environ['TEMP'] = str(cache/'tmp')
    os.environ['TMP'] = str(cache/'tmp')
    os.environ['XDG_CACHE_HOME'] = str(cache/'xdg')
    os.environ['MPLCONFIGDIR'] = str(cache/'matplotlib')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    if device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    if sys.platform.startswith('linux'):
        roots = site.getsitepackages()
        bins = [p for root in roots for p in glob.glob(root+'/nvidia/*/bin')]
        if bins:
            os.environ['PATH'] = os.pathsep.join(bins+[os.environ.get('PATH','')])
        # LD_LIBRARY_PATH is supplied before this Python process by run_benchmark.sh.
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError('TensorFlow is missing; follow the independent environment installation guide') from exc
    if tf.__version__ != '2.21.0':
        raise RuntimeError(f'expected TensorFlow 2.21.0, found {tf.__version__}; create a separately recorded version protocol to change it')
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.random.set_seed(20261108)
    physical = tf.config.list_physical_devices('GPU')
    if device == 'gpu':
        if not physical:
            raise RuntimeError('GPU requested but TensorFlow found no GPU; CPU fallback is disabled')
        tf.config.set_visible_devices(physical[0], 'GPU')
        tf.config.experimental.set_memory_growth(physical[0], True)
    tf.config.set_soft_device_placement(True)
    details = tf.config.experimental.get_device_details(physical[0]) if physical and device == 'gpu' else {}
    env = {'python': sys.version.split()[0], 'platform': platform.system(), 'machine': platform.machine(), 'cpu':platform.processor(),
           'requested_device': device, 'tensorflow': tf.__version__, 'numpy': np.__version__,
           'tf32_enabled': False, 'intra_op_threads': threads, 'inter_op_threads': 1,
           'gpu_name': details.get('device_name'), 'compute_capability': list(details.get('compute_capability',())),
           'packages': {name: metadata.version(name) for name in ['tensorflow','numpy','Pillow']},
           'build_cuda_version': tf.sysconfig.get_build_info().get('cuda_version'),
           'build_cudnn_version': tf.sysconfig.get_build_info().get('cudnn_version')}
    try:
        output=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader,nounits'],
                              capture_output=True,text=True,timeout=10,check=True).stdout.strip().splitlines()
        env['gpu_driver_query']=[dict(zip(['name','driver_version','memory_mib'],[v.strip() for v in line.split(',')])) for line in output]
    except (OSError,subprocess.SubprocessError):
        env['gpu_driver_query']=None
    env['installed_package_versions']={distribution.metadata['Name']:distribution.version
                                       for distribution in metadata.distributions() if distribution.metadata.get('Name')}
    target = '/GPU:0' if device == 'gpu' else '/CPU:0'
    with tf.device(target):
        result = tf.nn.conv2d(tf.ones([1,16,16,16],tf.float16),tf.ones([3,3,16,32],tf.float16),1,'VALID')
        maximum = float(tf.reduce_max(result).numpy())
    if maximum != 144.0:
        raise RuntimeError('real convolution returned an incorrect result')
    if device == 'gpu' and 'GPU:0' not in result.device:
        raise RuntimeError('real convolution output was not placed on GPU')
    env['convolution_probe'] = {'passed': True, 'dtype': 'float16', 'maximum':maximum,
                                'output_device': 'GPU:0' if 'GPU:0' in result.device else 'CPU:0'}
    return tf, env


class PoseModel:
    def __init__(self, tf, model_path, entry, device):
        from .data_metrics import joint_order_indices
        self.tf = tf
        self.target = '/GPU:0' if device == 'gpu' else '/CPU:0'
        with tf.device(self.target):
            self.model = tf.saved_model.load(str(model_path))
        if not hasattr(self.model, 'estimate_poses') or not hasattr(self.model, 'per_skeleton_joint_names'):
            raise RuntimeError('SavedModel lacks the required pose API')
        native = self.model.per_skeleton_joint_names['gpa_34']
        native = native.numpy() if hasattr(native, 'numpy') else native
        self.native_names = [v.decode('utf-8') if isinstance(v,(bytes,np.bytes_)) else str(v) for v in native]
        self.indices = joint_order_indices(self.native_names)
        resolution = self.model.crop_model.input_resolution
        resolution = int(np.asarray(resolution.numpy() if hasattr(resolution,'numpy') else resolution).item())
        if resolution != entry['input_hw'][0] or entry['input_hw'][0] != entry['input_hw'][1]:
            raise RuntimeError('model native resolution differs from the locked inventory')
        self.native_resolution = resolution

    def predict(self, rgb, box, intrinsic):
        tf = self.tf
        with tf.device(self.target):
            result = self.model.estimate_poses(
                image=tf.convert_to_tensor(rgb,tf.uint8), boxes=tf.convert_to_tensor(box[None],tf.float32),
                intrinsic_matrix=tf.convert_to_tensor(intrinsic,tf.float32),
                distortion_coeffs=tf.zeros([5],tf.float32), extrinsic_matrix=tf.eye(4,dtype=tf.float32),
                world_up_vector=tf.constant([0.,-1.,0.],tf.float32), default_fov_degrees=tf.constant(55.,tf.float32),
                internal_batch_size=tf.constant(1,tf.int32), antialias_factor=tf.constant(1,tf.int32),
                num_aug=tf.constant(1,tf.int32), average_aug=tf.constant(True), skeleton=tf.constant('gpa_34'))
            dense = {}
            for key,size in [('poses2d',2),('poses3d',3)]:
                value = result[key]
                if isinstance(value,tf.RaggedTensor):
                    value = value.to_tensor(default_value=float('nan'))
                array = np.asarray(value.numpy())
                if array.shape != (1,34,size) or not np.isfinite(array).all():
                    raise RuntimeError(f'expected finite {key}[1,34,{size}], received {array.shape}')
                dense[key] = array[0]
        return dense['poses2d'][self.indices], dense['poses3d'][self.indices], dense['poses2d'], dense['poses3d']
