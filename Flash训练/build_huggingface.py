"""Assemble huggingface/: the Flash weights, its confidence files and a small inference package without training code.

The inference functions are copied out of flash/*.py by name, so the released code cannot drift from the code that
produced the reported results. huggingface/flash_pose/pipeline.py, README.md, NOTICE.md and example.py are written by hand.
Weights are hard-linked (same disk, no extra space). Run again after the weights or the confidence files change.

  python build_huggingface.py
"""
import ast, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'huggingface'
sys.path.insert(0, str(ROOT))
from flash.common import read_json, sha256_file, write_json

MODULES = {
    'model.py': ('Flash network: ViT-B/16 encoder and deconvolution heatmap head.',
                 'import numpy as np\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\n\nfrom .common import POINTS\n',
                 [('model', ['sincos_2d', 'DropPath', 'Attention', 'Mlp', 'Block', 'PatchEmbed', 'Flash', 'build'])]),
    'codec.py': ('DARK heatmap decoding in the (size-1) pixel convention.',
                 'import torch\nfrom torch.nn import functional as F\n',
                 [('codec', ['from_heatmap', '_blur', 'decode', 'flip_heatmaps'])]),
    'geometry.py': ('Person crop and input normalisation.',
                    "import math\nimport numpy as np\nimport torch\n\nfrom .common import ROOT, read_json\n\nFLIP = np.array(read_json(ROOT / 'schemas/target69.json')['flip_indices'], np.int64)\n",
                    [('dataset', ['crop_matrix', 'box_center_size', 'MEAN', 'STD', 'to_input'])]),
    'quality.py': ('Per-point confidence: frozen-locator features, quality head and its calibration.',
                   'import math\nimport numpy as np\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\n\nfrom .codec import decode, flip_heatmaps, from_heatmap\nfrom .common import POINTS\nfrom .geometry import FLIP, to_input\n',
                   [('quality', ['autocast', '_to_original', '_diagnostics', 'infer', 'QualityHead', 'sigmoid', 'apply_calibration']),
                    ('confidence', ['head_outputs'])]),
    'ranges.py': ('95% ranges of the posture measures: propagation of the point radii and the joint head that corrects it.',
                  "import math\nimport numpy as np\nimport torch\nfrom torch import nn\n\nfrom . import posture\nfrom .quality import apply_calibration\n\n\ndef propagation_settings(config):\n    return config['propagation']\n",
                  [('measure_confidence', ['CHI2_95_2D', '_involved', 'raw_halfwidth', 'min_segment_px', 'to_report']),
                   ('measure_compare', ['unit']),
                   ('measure_head', ['LEVELS', 'PAIRS', 'PAIR_MEASURE', 'N_MEASURES', 'EPS', 'units', 'jacobian', 'build_inputs', 'MeasureHead',
                                     '_take', 'predict_raw', 'calibrated'])]),
}


def pick(module, names):
    """Source text of the named top-level statements, in file order."""
    text = (ROOT / 'flash' / f'{module}.py').read_text(encoding='utf-8'); lines = text.splitlines(); found, parts = set(), []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            own = {node.name}
        elif isinstance(node, ast.Assign):
            own = {t.id for t in node.targets if isinstance(t, ast.Name)}
        else:
            continue
        hit = own & set(names)
        if hit:
            start = min([node.lineno, *[d.lineno for d in getattr(node, 'decorator_list', [])]])
            found |= hit; parts.append(('\n\n' if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else '') + '\n'.join(lines[start - 1:node.end_lineno]))
    if set(names) - found:
        raise SystemExit(f'{module}.py lacks {sorted(set(names) - found)}')
    return '\n'.join(parts)


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True); target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def main():
    pkg = OUT / 'flash_pose'; ck = ROOT / 'work' / 'checkpoints'; config = read_json(ROOT / 'config.json')
    if config.get('locator_weights'):
        raise SystemExit('config.json points to other locator weights; this script packs the main weights.')
    for name, (doc, head, sources) in MODULES.items():
        body = '\n\n'.join(pick(m, names).strip('\n') for m, names in sources)
        (pkg / name).write_text(f'"""{doc}\nGenerated from the training code by build_huggingface.py; do not edit."""\nfrom __future__ import annotations\n{head}\n\n{body}\n',
                                encoding='utf-8', newline='\n')
    (pkg / 'posture.py').write_text((ROOT / 'flash/posture.py').read_text(encoding='utf-8'), encoding='utf-8', newline='\n')
    (pkg / 'common.py').write_text('"""Paths and constants."""\nimport json\nfrom pathlib import Path\n\nROOT = Path(__file__).resolve().parent\nPOINTS = 69\n\n\n'
                                   "def read_json(path):\n    return json.loads(Path(path).read_text(encoding='utf-8-sig'))\n", encoding='utf-8', newline='\n')
    schema = read_json(ROOT / 'schemas/target69.json')
    write_json(pkg / 'schemas/target69.json', schema)

    mc, info, cal, quality = (read_json(ck / f) for f in ('measure_calibration.json', 'measure_head.json', 'calibration.json', 'quality.json'))
    sha = {k: sha256_file(ck / f) for k, f in (('locator', 'best.safetensors'), ('quality', 'quality.safetensors'), ('head', 'measure_head.safetensors'),
                                               ('calibration', 'calibration.json'))}
    bound = [cal['locator_sha256'] == sha['locator'], quality['locator_sha256'] == sha['locator'], info['locator_sha256'] == sha['locator'],
             cal['quality_sha256'] == sha['quality'], info['quality_sha256'] == sha['quality'], info['weights_sha256'] == sha['head'],
             info['calibration_sha256'] == sha['calibration'], mc['calibration_sha256'] == sha['calibration']]
    if not all(bound):
        raise SystemExit('The confidence files do not belong to these weights.')
    link(ck / 'best.safetensors', OUT / 'model.safetensors')
    for f in ('quality.safetensors', 'measure_head.safetensors'):
        link(ck / f, OUT / 'confidence' / f)
    for f in ('quality.json', 'calibration.json', 'measure_head.json'):
        shutil.copyfile(ck / f, OUT / 'confidence' / f)
    keep = ('angle_scale_deg', 'ratio_scale', 'min_segment_px')
    write_json(OUT / 'config.json', {
        'model_type': 'zzposture-flash', 'points': 69, 'parameters': 90191429, 'model': config['model'],
        'labels': {'heatmap_sigma': config['labels']['heatmap_sigma']}, 'augment': {'padding': config['augment']['padding']},
        'metric_tune': {k: config['metric_tune'][k] for k in keep}, 'propagation': {'samples': mc['samples'], 'seed': mc['seed']},
        'weights_sha256': sha['locator']})
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    print('Built', OUT, f'({size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
