"""Inference with optional flip test, PCK/EPE metrics, and the comparison with the teacher models."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from .common import GROUPS, ROOT, read_json
from .dataset import FLIP, Crops, quiet_worker, to_input

PARTS = {'all69': list(range(69)), **GROUPS, 'public23': list(range(23))}


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else torch.autocast('cpu', enabled=False)


def predict(model, pixels, matrix, device, flip=True, sigma=2.0):
    """Original-image coordinates (B,69,2) and heatmap peaks for a batch of crops (same decoding as the confidence path)."""
    from .quality import infer
    return infer(model, pixels, matrix, device, flip, sigma)


class Metrics:
    def __init__(self):
        self.dist = []; self.norm = []; self.mask = []

    def add(self, pred, truth, mask, bbox):
        d = np.linalg.norm(pred - truth, axis=-1)
        self.dist.append(d); self.norm.append(d / np.linalg.norm(bbox[:, 2:], axis=-1, keepdims=True)); self.mask.append(mask)

    def summary(self):
        d = np.concatenate(self.dist); r = np.concatenate(self.norm); m = np.concatenate(self.mask)
        out = {'people': int(len(d))}
        for name, ix in PARTS.items():
            mm = m[:, ix]
            if not mm.any():
                continue
            a = d[:, ix][mm]; b = r[:, ix][mm]
            out[name] = {'points': int(mm.sum()), 'pck05': float((b <= .05).mean() * 100), 'pck10': float((b <= .10).mean() * 100),
                         'epe': float(a.mean()), 'nme': float(b.mean())}
        return out


def evaluate_role(model, config, role, device, flip=True, data=None, limit=None, log=None):
    dataset = Crops(config, role, train=False, data=data)
    indices = range(len(dataset)) if limit is None else range(min(limit, len(dataset)))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, list(indices)), batch_size=config['train']['eval_batch'],
                                         num_workers=config['train']['workers'], shuffle=False,
                                         worker_init_fn=quiet_worker)
    was_training = model.training; model.eval(); metrics = Metrics()
    for batch in loader:
        xy, _ = predict(model, batch['pixels'], batch['matrix'], device, flip, config['labels']['heatmap_sigma'])
        metrics.add(xy.cpu().numpy(), batch['truth'].numpy(), batch['gt'].numpy(), batch['bbox'].numpy())
    model.train(was_training)
    return metrics.summary()


# ---- Comparison on the fixed 133-point test set used for the teacher experiments ----

PROJECT = ROOT.parent
SUBSET = PROJECT / '133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001'
TEACHER_RUN = PROJECT / '133点模型测试/实验/20261109_full_cuda_001/models'
SAPIENS = PROJECT / 'Sapiens2教师实验/实验/2026-11-12_云端回收001/runs/2026-11-12_full_001/predictions69.jsonl'
COMPARE_GROUPS = {'all61': range(61), 'body17': range(17), 'foot6': range(17, 23), 'face38': range(23, 61), 'public23': range(23)}


def teacher_test_set():
    schema = read_json(ROOT / 'schemas/target69.json')
    src = [p['source_index_wholebody133'] for p in schema['points']][:61]
    ann = read_json(SUBSET / 'annotations.json')
    images = {i['id']: i for i in ann['images']}; anns = {a['id']: a for a in ann['annotations']}
    valid = {}
    for line in (SUBSET / 'validity_masks.jsonl').read_text(encoding='utf-8').splitlines():
        j = json.loads(line); valid[j['annotation_id']] = np.asarray(j['valid_mask'], bool)
    people = [json.loads(l)['annotation_id'] for l in (TEACHER_RUN / 'rtmw-l-384/predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    n = len(people)
    data = {'ids': np.array([f'test133:{a}' for a in people]), 'family': np.zeros(n, np.uint8),
            'rel': np.array([str(SUBSET / 'images' / images[anns[a]['image_id']]['file_name']) for a in people]),
            'size': np.zeros((n, 2), np.int32), 'bbox': np.zeros((n, 4), np.float32),
            'xy': np.zeros((n, 69, 2), np.float32), 'gt': np.zeros((n, 69), bool), 'pseudo': np.zeros((n, 69), bool)}
    for i, aid in enumerate(people):
        a = anns[aid]
        k = np.asarray(a['keypoints'] + a['foot_kpts'] + a['face_kpts'] + a['lefthand_kpts'] + a['righthand_kpts'], float).reshape(133, 3)
        data['xy'][i, :61] = k[src, :2]; data['gt'][i, :61] = valid[aid][src]; data['bbox'][i] = a['bbox']
        img = images[a['image_id']]; data['size'][i] = (img['width'], img['height'])
    return people, data, src


def teacher_predictions(people, src):
    out = {}
    for d in sorted(TEACHER_RUN.iterdir()):
        f = d / 'predictions.jsonl'
        if f.is_file():
            rows = {j['annotation_id']: np.asarray(j['keypoints_2d'], float)[src] for j in map(json.loads, f.read_text(encoding='utf-8').splitlines())}
            out[d.name] = np.stack([rows[a] for a in people])
    if SAPIENS.is_file():
        rows = {}
        for j in map(json.loads, SAPIENS.read_text(encoding='utf-8').splitlines()):
            rows[j['annotation_id']] = np.asarray([[np.nan, np.nan] if v is None else v for v in j['keypoints_2d']], float)[:61]
        out['sapiens2-5b'] = np.stack([rows[a] for a in people])
    return out


def score(pred, data):
    res = {}
    d = np.linalg.norm(pred - data['xy'][:, :61], axis=-1); diag = np.hypot(data['bbox'][:, 2], data['bbox'][:, 3])[:, None]
    for name, ix in COMPARE_GROUPS.items():
        ix = list(ix); m = data['gt'][:, ix] & np.isfinite(d[:, ix])
        if not m.any() or np.isnan(pred[:, ix]).all(axis=(0, 2)).any():   # a model without some of these points
            continue
        res[name] = {'points': int(m.sum()), 'pck05': float(((d[:, ix] / diag)[m] <= .05).mean() * 100), 'epe': float(d[:, ix][m].mean())}
    return res


def compare_with_teachers(model, config, device, flip=True):
    people, data, src = teacher_test_set()
    config = {**config, 'gpa_images': '/', 'local_images': '/'}   # paths in `rel` are absolute here
    dataset = Crops(config, 'test133', train=False, data=data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config['train']['eval_batch'], num_workers=config['train']['workers'])
    model.eval(); preds = []
    for batch in loader:
        xy, _ = predict(model, batch['pixels'], batch['matrix'], device, flip, config['labels']['heatmap_sigma'])
        preds.append(xy.cpu().numpy()[:, :61])
    table = {'flash': score(np.concatenate(preds), data)}
    for name, pred in teacher_predictions(people, src).items():
        table[name] = score(pred, data)
    return table
