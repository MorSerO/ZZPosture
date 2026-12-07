"""Strict GPA34 alignment and FP64 metrics; no model runtime dependency."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Mapping, Sequence

import numpy as np


GPA_JOINT_NAMES = tuple((
    'pelv,spin,spi1,spi2,spi3,neck,head,htop,rcla,rsho,relb,rwri,rhan,rfin,'
    'rthu,rthu2,lcla,lsho,lelb,lwri,lhan,lfin,lthu,lthu2,rhip,rkne,rank,rfoo,'
    'rtoe,lhip,lkne,lank,lfoo,ltoe').split(','))
ROOT_JOINT_INDEX = 0
GPA_JOINT_LABELS = ('骨盆中心','脊柱节点0','脊柱节点1','脊柱节点2','脊柱节点3','颈部节点','头部节点','头顶',
                    '右锁骨节点','右肩','右肘','右腕','右手节点','右指端节点','右拇指节点1','右拇指节点2',
                    '左锁骨节点','左肩','左肘','左腕','左手节点','左指端节点','左拇指节点1','左拇指节点2',
                    '右髋','右膝','右踝','右足节点','右趾端','左髋','左膝','左踝','左足节点','左趾端')
GPA_BODY_PARTS = (
    ('head_neck','头颈',(5,6,7)), ('trunk','躯干与骨盆中心',(0,1,2,3,4)),
    ('left_arm','左肩臂',(16,17,18,19)), ('right_arm','右肩臂',(8,9,10,11)),
    ('left_hand','左手',(20,21,22,23)), ('right_hand','右手',(12,13,14,15)),
    ('left_leg','左下肢',(29,30,31)), ('right_leg','右下肢',(24,25,26)),
    ('left_foot','左足',(32,33)), ('right_foot','右足',(27,28)),
)

# Explicit known naming convention, rather than an arbitrary suffix heuristic.
GPA_NAME_ALIASES = {name + '_gpa': name for name in GPA_JOINT_NAMES}


class DataIntegrityError(ValueError):
    pass


class InvalidPredictionError(ValueError):
    pass


class IncompleteEvaluationError(ValueError):
    pass


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _name(value) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode('utf-8', errors='strict')
    if not isinstance(value, str) or not value.strip():
        raise DataIntegrityError('joint names must be nonempty strings')
    return value.strip()


def joint_order_indices(model_names: Sequence, target_names: Sequence = GPA_JOINT_NAMES,
                        aliases: Mapping[str, str] | None = None) -> np.ndarray:
    """Indices selecting model outputs in target order; unknown names fail closed."""
    targets = tuple(_name(v) for v in target_names)
    if len(set(targets)) != len(targets):
        raise DataIntegrityError('target joint names are duplicated')
    alias_table = dict(GPA_NAME_ALIASES)
    if aliases is not None:
        alias_table.update({_name(k): _name(v) for k, v in aliases.items()})
    native = tuple(_name(v) for v in model_names)
    canonical = tuple(alias_table.get(v, v) for v in native)
    if len(set(native)) != len(native) or len(set(canonical)) != len(canonical):
        raise DataIntegrityError('model joint names or aliases are duplicated')
    if len(canonical) != len(targets) or set(canonical) != set(targets):
        missing = sorted(set(targets) - set(canonical))
        extra = sorted(set(canonical) - set(targets))
        raise DataIntegrityError(f'joint schema mismatch: missing={missing}; extra={extra}')
    return np.asarray([canonical.index(v) for v in targets], dtype=np.int64)


def _array(value, shape, label, prediction=False):
    error = InvalidPredictionError if prediction else DataIntegrityError
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise error(f'{label} is not numeric') from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise error(f'{label} must be finite and shaped {shape}, got {result.shape}')
    return result


def project_points(points3d, intrinsic):
    xyz = _array(points3d, (34, 3), 'reference 3D')
    matrix = _array(intrinsic, (3, 3), 'intrinsic matrix')
    if (xyz[:, 2] <= 0).any():
        raise DataIntegrityError('reference 3D depth must be positive')
    return xyz[:, :2] / xyz[:, 2:3] * np.diag(matrix)[:2] + matrix[:2, 2]


def tight_bbox_xywh(points2d):
    xy = _array(points2d, (34, 2), 'reference 2D')
    lower = xy.min(axis=0)
    size = xy.max(axis=0) - lower
    if (size <= 0).any():
        raise DataIntegrityError('reference joint-derived box has zero extent')
    return np.r_[lower, size].astype(np.float64)


@dataclass(frozen=True)
class PoseSample:
    image_id: int
    annotation_id: int
    image_path: Path
    camera_id: str
    width: int
    height: int
    gt2d: np.ndarray
    gt3d: np.ndarray
    intrinsic: np.ndarray
    bbox_xywh: np.ndarray
    bbox_diag: float
    image_sha256: str = ''


class GPADataset:
    """Validate the complete sealed subset before selecting smoke/pilot inputs."""
    def __init__(self, root, expected_images=1000, verify_hashes=True):
        self.root = Path(root).resolve()
        annotation_path = self.root / 'annotations.json'
        sample_path = self.root / 'sample_manifest.json'
        checks_path = self.root / 'checksums.json'
        try:
            data = json.loads(annotation_path.read_text(encoding='utf-8'))
            manifest = json.loads(sample_path.read_text(encoding='utf-8'))
            checksums = json.loads(checks_path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise DataIntegrityError('cannot read the subset annotation/manifest/checksum files') from exc
        self.joint_names = tuple(data.get('joint_names', ()))
        if self.joint_names != GPA_JOINT_NAMES:
            raise DataIntegrityError('dataset is not in the verified GPA34 source order')
        if data.get('variant') != 'official_cropped' or data.get('split') != 'official_test':
            raise DataIntegrityError('expected the official cropped test subset')
        images = data.get('images', [])
        annotations = data.get('source_annotations', [])
        items = manifest.get('items', [])
        if not (len(images) == len(annotations) == len(items) == expected_images):
            raise DataIntegrityError(f'expected exactly {expected_images} image/annotation/manifest records')
        if manifest.get('images') != expected_images:
            raise DataIntegrityError('sample manifest image count disagrees')
        for key, records in [('image_id', images), ('annotation_id', images), ('id', annotations),
                             ('image_id', annotations), ('image_id', items)]:
            values = [r.get(key) for r in records]
            if any(not isinstance(v, int) or isinstance(v, bool) for v in values) or len(set(values)) != expected_images:
                raise DataIntegrityError(f'duplicate or invalid {key}')
        if [x['image_id'] for x in images] != [x['image_id'] for x in items]:
            raise DataIntegrityError('dataset and fixed sample order disagree')
        for required in ['annotations.json', 'sample_manifest.json']:
            if required not in checksums:
                raise DataIntegrityError(f'{required} missing from checksum inventory')
        checked = 0
        if verify_hashes:
            for relative, record in checksums.items():
                path = (self.root / relative).resolve()
                if not path.is_relative_to(self.root):
                    raise DataIntegrityError('checksum entry escapes the subset folder')
                if not path.is_file() or path.stat().st_size != record.get('bytes') or file_sha256(path) != record.get('sha256'):
                    raise DataIntegrityError(f'checksum mismatch: {relative}')
                checked += 1
        by_annotation = {a['id']: a for a in annotations}
        self.samples = []
        for row, item in zip(images, items):
            if row.get('split') != 'official_test' or row.get('source_variant') != 'official_cropped':
                raise DataIntegrityError('image variant or split disagrees')
            source = by_annotation.get(row['annotation_id'])
            if source is None or source.get('image_id') != row['image_id']:
                raise DataIntegrityError('image and annotation identity mismatch')
            if source.get('istests') not in (True, 1) or source.get('istrains') not in (False, 0):
                raise DataIntegrityError('non-test source record')
            for field in ['image_id', 'annotation_id', 'file_name', 'camera_id', 'sha256']:
                if item.get(field) != row.get(field):
                    raise DataIntegrityError(f'sample manifest disagrees on {field}')
            relative = row['file_name']
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root / 'images') or not path.is_file():
                raise DataIntegrityError('image path is missing or escapes its folder')
            if relative not in checksums or checksums[relative]['sha256'] != row.get('sha256'):
                raise DataIntegrityError('image hash records disagree')
            width, height = row.get('width'), row.get('height')
            if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0:
                raise DataIntegrityError('invalid image dimensions')
            with path.open('rb') as stream:
                header = stream.read(24)
            if len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n' or struct.unpack('>II', header[16:24]) != (width, height):
                raise DataIntegrityError('PNG header and declared image dimensions disagree')
            gt2d = _array(row['keypoints_2d'], (34, 2), 'retained reference 2D')
            gt3d = _array(row['keypoints_3d_camera'], (34, 3), 'retained reference 3D')
            if not np.array_equal(gt2d, _array(source['joint_imgs'], (34, 2), 'source reference 2D')):
                raise DataIntegrityError('retained 2D reference was modified')
            if not np.array_equal(gt3d, _array(source['joint_cams'], (3, 34), 'source reference 3D').T):
                raise DataIntegrityError('retained 3D reference was modified')
            focal = _array(source['c_f'], (2,), 'cropped focal lengths')
            center = _array(source['c_c'], (2,), 'cropped principal point')
            if (focal <= 0).any() or not np.array_equal(focal, _array(row['camera_intrinsics']['f'], (2,), 'retained focal lengths')) or not np.array_equal(center, _array(row['camera_intrinsics']['c'], (2,), 'retained principal point')):
                raise DataIntegrityError('cropped camera parameters disagree')
            intrinsic = np.asarray([[focal[0], 0., center[0]], [0., focal[1], center[1]], [0., 0., 1.]], dtype=np.float64)
            if np.linalg.norm(project_points(gt3d, intrinsic) - gt2d, axis=1).max() > 0.1:
                raise DataIntegrityError('cropped camera and 2D/3D reference disagree')
            box = tight_bbox_xywh(gt2d)
            self.samples.append(PoseSample(row['image_id'], row['annotation_id'], path, str(row['camera_id']),
                                           width, height, gt2d, gt3d, intrinsic, box,
                                           float(np.linalg.norm(box[2:])), row['sha256']))
        declared_paths = {sample.image_path for sample in self.samples}
        actual_paths = {p.resolve() for p in (self.root / 'images').rglob('*') if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'}}
        if declared_paths != actual_paths:
            raise DataIntegrityError('image folder contains missing or unlisted images')
        identity = {'annotations_sha256': file_sha256(annotation_path),
                    'sample_manifest_sha256': file_sha256(sample_path), 'joint_names': self.joint_names,
                    'images': [(s.image_id, s.annotation_id, s.image_sha256) for s in self.samples]}
        self.fingerprint = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
        self.audit = {'image_count': len(self.samples), 'joint_count': 34,
                      'camera_counts': dict(Counter(s.camera_id for s in self.samples)),
                      'dimensions_wh': sorted({(s.width, s.height) for s in self.samples}),
                      'variant': 'official_cropped', 'split': 'official_test',
                      'hashes_checked': verify_hashes, 'checksummed_files_checked': checked,
                      'dataset_fingerprint': self.fingerprint, 'globally_uniform_random_sample': False,
                      'reference_bbox': 'all 34 reference points; tight; unclipped; unpadded'}

    def select_samples(self, limit=None):
        if limit is None or limit == len(self.samples):
            return list(self.samples)
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= len(self.samples):
            raise ValueError('limit must be between 1 and the complete subset size')
        grouped = {camera: [s for s in self.samples if s.camera_id == camera]
                   for camera in sorted({s.camera_id for s in self.samples})}
        selected = []
        depth = 0
        while len(selected) < limit:
            for camera in grouped:
                if depth < len(grouped[camera]) and len(selected) < limit:
                    selected.append(grouped[camera][depth])
            depth += 1
        return selected


def similarity_align_no_reflection(predicted, reference):
    """Least-squares scale/rotation/translation alignment with det(rotation)=+1."""
    x = _array(predicted, (34, 3), 'predicted 3D', prediction=True)
    y = _array(reference, (34, 3), 'reference 3D')
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x0, y0 = x - x_mean, y - y_mean
    variance = float(np.sum(x0 * x0))
    if variance <= 1e-12 or float(np.sum(y0 * y0)) <= 1e-12:
        raise InvalidPredictionError('similarity alignment is undefined for a constant point cloud')
    u, singular, vt = np.linalg.svd(x0.T @ y0)
    sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1.
    rotation = (u * sign) @ vt
    scale = float(np.sum(singular * sign) / variance)
    if not np.isfinite(scale) or scale <= 0 or np.linalg.det(rotation) < 0.999999:
        raise InvalidPredictionError('invalid proper similarity alignment')
    aligned = scale * (x - x_mean) @ rotation + y_mean
    return aligned


def evaluate_pose(pred2d, pred3d, sample: PoseSample):
    xy = _array(pred2d, (34, 2), 'predicted 2D', prediction=True)
    xyz = _array(pred3d, (34, 3), 'predicted 3D', prediction=True)
    if not np.isfinite(sample.bbox_diag) or sample.bbox_diag <= 0:
        raise DataIntegrityError('invalid normalization diagonal')
    e2d = np.linalg.norm(xy - sample.gt2d, axis=1)
    normalized = e2d / max(sample.bbox_diag, 1e-12)
    absolute = np.linalg.norm(xyz - sample.gt3d, axis=1)
    pred_relative = xyz - xyz[ROOT_JOINT_INDEX]
    gt_relative = sample.gt3d - sample.gt3d[ROOT_JOINT_INDEX]
    relative = np.linalg.norm(pred_relative - gt_relative, axis=1)
    aligned = similarity_align_no_reflection(xyz, sample.gt3d)
    pa = np.linalg.norm(aligned - sample.gt3d, axis=1)
    return {'image_id': sample.image_id, 'annotation_id': sample.annotation_id, 'camera_id': sample.camera_id,
            'pck_bboxdiag_005': float(np.mean(normalized <= 0.05)),
            'pck_bboxdiag_010': float(np.mean(normalized <= 0.10)),
            'pck05_pct': float(np.mean(normalized <= 0.05)*100),
            'pck10_pct': float(np.mean(normalized <= 0.10)*100),
            'mean_error_px': float(e2d.mean()), 'normalized_mean_error': float(normalized.mean()),
            'mean_2d_error_px': float(e2d.mean()), 'nme_bboxdiag': float(normalized.mean()),
            'absolute_mpjpe_mm': float(absolute.mean()), 'root_relative_mpjpe_mm': float(relative.mean()),
            'pa_mpjpe_mm': float(pa.mean()), 'pck3d_150mm': float(np.mean(relative <= 150.)),
            'joint_2d_error_px': e2d, 'joint_absolute_3d_error_mm': absolute,
            'joint_root_relative_3d_error_mm': relative, 'joint_pa_3d_error_mm': pa}


class MetricAccumulator:
    def __init__(self, expected_samples=None):
        self.expected_ids = None if expected_samples is None else {s.annotation_id for s in expected_samples}
        if expected_samples is not None and len(self.expected_ids) != len(expected_samples):
            raise DataIntegrityError('expected sample IDs are duplicated')
        self.per_instance_rows = []
        self.failures = []
        self._ids = set()
        self._joint_arrays = {k: [] for k in ('joint_2d_error_px', 'joint_absolute_3d_error_mm',
                                             'joint_root_relative_3d_error_mm', 'joint_pa_3d_error_mm')}
        self._diagonals = []

    def record_failure(self, sample, error):
        self.failures.append({'image_id': sample.image_id, 'annotation_id': sample.annotation_id,
                              'error_type': type(error).__name__})

    def add(self, sample, pred2d, pred3d):
        try:
            if sample.annotation_id in self._ids:
                raise DataIntegrityError('duplicate prediction for an annotation')
            if self.expected_ids is not None and sample.annotation_id not in self.expected_ids:
                raise DataIntegrityError('prediction is not in the selected sample set')
            result = evaluate_pose(pred2d, pred3d, sample)
        except Exception as exc:
            self.record_failure(sample, exc)
            raise
        self._ids.add(sample.annotation_id)
        for key in self._joint_arrays:
            self._joint_arrays[key].append(result[key])
        self._diagonals.append(sample.bbox_diag)
        self.per_instance_rows.append({k: v for k, v in result.items() if not k.startswith('joint_')})
        return result

    def _require_complete(self):
        if self.failures:
            raise IncompleteEvaluationError(f'{len(self.failures)} failed samples prevent a success summary')
        if not self.per_instance_rows:
            raise IncompleteEvaluationError('no evaluated samples')
        if self.expected_ids is not None and self._ids != self.expected_ids:
            raise IncompleteEvaluationError('prediction IDs do not exactly match the selected sample set')

    def summary(self):
        self._require_complete()
        keys = [k for k in self.per_instance_rows[0] if k not in {'image_id', 'annotation_id', 'camera_id'}]
        result = {k: float(np.mean([r[k] for r in self.per_instance_rows])) for k in keys}
        result.update(sample_count=len(self.per_instance_rows), joint_count=34,
                      evaluated_points=len(self.per_instance_rows) * 34,
                      p95_2d_error_px=float(np.percentile(np.stack(self._joint_arrays['joint_2d_error_px']), 95)),
                      p95_root_relative_3d_error_mm=float(np.percentile(np.stack(self._joint_arrays['joint_root_relative_3d_error_mm']), 95)))
        result.update(persons=len(self.per_instance_rows), labelled_keypoints=len(self.per_instance_rows)*34,
                      pck_bboxdiag_005_pct=result['pck_bboxdiag_005']*100,
                      pck_bboxdiag_010_pct=result['pck_bboxdiag_010']*100,
                      mean_person_oks=None, coco_AP_pct=None, coco_AP50_pct=None, coco_AP75_pct=None,
                      oks_ap_status='not_defined_for_this_GPA34_reference_schema')
        return result

    def per_joint_rows(self):
        self._require_complete()
        values = {k: np.stack(v) for k, v in self._joint_arrays.items()}
        diagonal = np.asarray(self._diagonals)[:, None]
        rows = []
        for index, name in enumerate(GPA_JOINT_NAMES):
            error = values['joint_2d_error_px'][:, index]
            relative = values['joint_root_relative_3d_error_mm'][:, index]
            normalized=error/np.maximum(diagonal[:,0],1e-12)
            rows.append({'joint_index': index, 'joint_name': name, 'joint_cn':GPA_JOINT_LABELS[index], 'count': len(error),
                         'mean_error_px':float(error.mean()),'normalized_mean_error':float(normalized.mean()),
                         'pck05_pct':float(np.mean(normalized<=.05)*100),'pck10_pct':float(np.mean(normalized<=.10)*100),
                         'pck_bboxdiag_005_pct':float(np.mean(normalized<=.05)*100),
                         'pck_bboxdiag_010_pct':float(np.mean(normalized<=.10)*100),
                         'mean_2d_error_px': float(error.mean()), 'p95_2d_error_px': float(np.percentile(error, 95)),
                         'nme_bboxdiag': float((error / diagonal[:, 0]).mean()),
                         'pck_bboxdiag_005': float(np.mean(normalized<=.05)),
                         'pck_bboxdiag_010': float(np.mean(normalized<=.10)),
                         'absolute_mpjpe_mm': float(values['joint_absolute_3d_error_mm'][:, index].mean()),
                         'root_relative_mpjpe_mm': float(relative.mean()),
                         'pa_mpjpe_mm': float(values['joint_pa_3d_error_mm'][:, index].mean()),
                         'pck3d_150mm': float(np.mean(relative <= 150.))})
        return rows

    def per_body_part_rows(self):
        self._require_complete()
        arrays={k:np.stack(v) for k,v in self._joint_arrays.items()}
        diagonal=np.maximum(np.asarray(self._diagonals)[:,None],1e-12)
        rows=[]
        for key,label,indices in GPA_BODY_PARTS:
            error=arrays['joint_2d_error_px'][:,indices]
            normalized=error/diagonal
            relative=arrays['joint_root_relative_3d_error_mm'][:,indices]
            rows.append({'body_part_id':key,'body_part':label,'joint_indices':','.join(map(str,indices)),
                         'joints_per_person':len(indices),'persons':len(error),'labelled_keypoints':int(error.size),
                         'pck_bboxdiag_005_pct':float(np.mean(normalized<=.05)*100),
                         'pck_bboxdiag_010_pct':float(np.mean(normalized<=.10)*100),
                         'mean_error_px':float(error.mean()),'normalized_mean_error':float(normalized.mean()),
                         'p95_error_px':float(np.percentile(error,95)),
                         'root_relative_mpjpe_mm':float(relative.mean()),
                         'absolute_mpjpe_mm':float(arrays['joint_absolute_3d_error_mm'][:,indices].mean()),
                         'pa_mpjpe_mm':float(arrays['joint_pa_3d_error_mm'][:,indices].mean())})
        return rows
