"""Offline build tool. Only an explicit invocation creates a Flash ONNX graph."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / 'Flash训练' / 'huggingface'
OUTPUT = ROOT / 'edge' / 'work' / 'model'


def checksum(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def export(precision):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import onnx
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(MODEL))
    from flash_pose import posture
    from flash_pose.model import build

    cfg = json.loads((MODEL / 'config.json').read_text(encoding='utf-8-sig'))
    schema = json.loads((MODEL / 'flash_pose/schemas/target69.json').read_text(encoding='utf-8-sig'))
    weights = MODEL / 'model.safetensors'
    if checksum(weights) != cfg['weights_sha256']:
        raise ValueError('Flash 权重与发布清单不匹配')
    model = build(cfg).cpu().eval()
    model.load_state_dict(load_file(str(weights), device='cpu'), strict=True)
    hw = cfg['model']['input_hw']
    padding = cfg['augment']['padding']
    measures = [{**{k: item[k] for k in ('name', 'group', 'kind', 'ids', 'segments')},
                 'unit': posture.report_units(item['name'])} for item in posture._R]
    if len(measures) != 37 or len(schema['points']) != 69:
        raise ValueError('当前端侧协议需要 69 点和 37 项体态量')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
        base = Path(folder) / 'base.onnx'
        graph = Path(folder) / 'converted.onnx'
        with torch.no_grad():
            torch.onnx.export(model, (torch.zeros(1, 3, *hw, device='cpu'),), str(base),
                              opset_version=17, input_names=['image'], output_names=['heatmaps'],
                              dynamo=False, external_data=False)
        if precision == 'int8':
            from onnxruntime.quantization import QuantType, quantize_dynamic
            quantize_dynamic(str(base), str(graph), op_types_to_quantize=['MatMul', 'Gemm'],
                             weight_type=QuantType.QInt8, per_channel=True,
                             extra_options={'MatMulConstBOnly': True})
        elif precision == 'fp16':
            # Store large FP32 constants in half precision. Cast back before use
            # to keep operators portable on devices without native FP16 kernels.
            import numpy as np
            net = onnx.load(str(base))
            casts = []
            for tensor in net.graph.initializer:
                if tensor.data_type != onnx.TensorProto.FLOAT or math.prod(tensor.dims) < 1024:
                    continue
                array = onnx.numpy_helper.to_array(tensor).astype(np.float16)
                if not np.isfinite(array).all():
                    raise ValueError(f'FP16 overflow in {tensor.name}')
                original = tensor.name
                tensor.CopyFrom(onnx.numpy_helper.from_array(array, name=original + '_fp16'))
                casts.append(onnx.helper.make_node('Cast', [tensor.name], [original], to=onnx.TensorProto.FLOAT))
            nodes = list(net.graph.node)
            del net.graph.node[:]
            net.graph.node.extend(casts + nodes)
            onnx.save(net, str(graph))
        else:
            graph = base
        onnx.checker.check_model(str(graph))
        name = 'flash-' + checksum(graph) + '.onnx'
        meta = dict(version=1, file=name, precision=precision, weights_sha256=cfg['weights_sha256'],
                    input_hw=hw, heatmap_hw=model.heatmap_hw(), padding=padding, sigma=cfg['labels']['heatmap_sigma'],
                    points=[{'id': row['id'], 'label': row['label']} for row in schema['points']],
                    flip_indices=schema['flip_indices'], measures=measures,
                    minimum_fraction=cfg['metric_tune']['min_segment_px'] * padding / math.hypot(*hw))
        manifest = Path(folder) / 'flash.json'
        manifest.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        graph.replace(OUTPUT / name)
        shutil.copyfile(MODEL / 'NOTICE.md', OUTPUT / 'NOTICE.md')
        manifest.replace(OUTPUT / 'flash.json')
    print('Exported', OUTPUT / name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'int8'], default='fp32')
    export(parser.parse_args().precision)
