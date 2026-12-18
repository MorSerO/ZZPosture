"""找人、调用 Flash、检查画质。这里只产生数据，不做判断。"""
from __future__ import annotations
import hashlib
import sys
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import extra
from .config import resolve

DETECTOR_SHA = 'fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533'
DETECTOR_URL = 'https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth'


def open_photo(path):
    """按拍摄方向摆正，只取像素；拍摄时间、定位等附加信息不会进入后续任何一步。"""
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert('RGB')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class Engine:
    """模型在第一次用到时才载入。"""

    def __init__(self, config):
        self.config = config; self._flash = self._detector = self._posture = None

    @property
    def flash_folder(self):
        folder = resolve(self.config['flash_model'])
        if not (folder / 'model.safetensors').is_file():
            folder = resolve('models/flash')
        if not (folder / 'model.safetensors').is_file():
            raise RuntimeError('找不到 Flash 模型。请先运行 setup，或在 config.json 的 flash_model 里填模型文件夹。')
        return folder

    @property
    def flash(self):
        if self._flash is None:
            folder = str(self.flash_folder)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            from flash_pose import FlashPose
            self._flash = FlashPose.from_pretrained(folder, self.config['device'])
        return self._flash

    @property
    def posture(self):
        """flash_pose 里的体态量定义；单独取用时不载入权重。"""
        if self._posture is None:
            folder = str(self.flash_folder)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            from flash_pose import posture
            self._posture = posture
        return self._posture

    @property
    def detector(self):
        if self._detector is None:
            import torch
            from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
            path = resolve(self.config['detector'])
            if not path.is_file():
                raise RuntimeError('找不到人体检测模型。请先运行 setup。')
            if sha256(path) != DETECTOR_SHA:
                raise RuntimeError('人体检测模型的校验值不对，请删除后重新运行 setup。')
            net = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            self._detector = net.to(self.flash.device).eval()
        return self._detector

    def find_people(self, image, threshold=0.6):
        """返回 [{'box': [x, y, 宽, 高], 'score': 分数}]，从大到小。"""
        import torch
        pixels = torch.from_numpy(np.asarray(image, np.uint8).copy()).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            out = self.detector([pixels.to(self.flash.device)])[0]
        keep = (out['labels'] == 1) & (out['scores'] >= threshold)
        people = [{'box': [round(float(v), 1) for v in (a, b, c - a, d - b)], 'score': round(float(s), 3)}
                  for (a, b, c, d), s in zip(out['boxes'][keep].cpu().tolist(), out['scores'][keep].cpu().tolist())]
        return sorted(people, key=lambda p: -p['box'][2] * p['box'][3])

    def predict(self, image, box):
        return self.flash.predict(image, box=box)

    def measure(self, image, box):
        """完整测量：全身一遍，再放大头肩一遍。脸部的点和指标用第二遍的结果，其余用第一遍的；最后补上站姿的两项。"""
        return self._finish_measure(image, self.predict(image, box))

    def measure_with_expansion(self, image, box):
        """返回最终人体框和测量结果。仅在扩框后重新定位全身，首轮结果只用于本次请求。"""
        first = self.predict(image, box)
        wider = widen_box(first, image.size, box)
        if wider is not None:
            return wider, self.measure(image, wider)
        return box, self._finish_measure(image, first)

    def _finish_measure(self, image, result):
        close = self.predict(image, extra.head_box(result['points'], image.size))
        points = [b if a['id'][0] == 'F' else a for a, b in zip(result['points'], close['points'])]; face = {m['measure']: m for m in close['measures']}
        return {**result, 'points': points, 'measures': [face[m['measure']] if m['measure'] in extra.FACE else m for m in result['measures']] + extra.rows(points)}


def photo_quality(image, box):
    """画面的客观情况；阈值是经验值，只用来提醒，不用来拒绝照片。"""
    x, y, w, h = box; W, H = image.size
    crop = image.crop((int(max(0, x)), int(max(0, y)), int(min(W, x + w)) or 1, int(min(H, y + h)) or 1)).convert('L')
    crop = crop.resize((max(8, round(crop.width * 512 / max(crop.size))), max(8, round(crop.height * 512 / max(crop.size)))), Image.Resampling.BILINEAR)
    grey = np.asarray(crop, np.float32)
    lap = np.asarray(crop.filter(ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), scale=1, offset=128)), np.float32)
    sharp = float(lap[1:-1, 1:-1].var()); margin = 0.01 * max(W, H); notes = []
    edges = [name for name, hit in (('左', x <= margin), ('上', y <= margin), ('右', x + w >= W - margin), ('下', y + h >= H - margin)) if hit]
    if h < 250:
        notes.append('人物高度不到 250 像素，点位会更不准')
    if sharp < 60:
        notes.append('人物区域偏糊')
    if grey.mean() < 60:
        notes.append('人物区域偏暗')
    if grey.mean() > 200:
        notes.append('人物区域偏亮')
    if edges:
        notes.append('人物碰到画面' + '、'.join(edges) + '边，可能没拍全')
    return {'photo_size': [W, H], 'person_height_px': round(h), 'sharpness': round(sharp, 1), 'brightness': round(float(grey.mean()), 1),
            'touches_edges': edges, 'notes': notes}


def _xy(result):
    return {p['id']: np.array([p['x'], p['y']]) for p in result['points']}


def _angle(a, b, c):
    u, v = a - b, c - b
    return float(np.degrees(np.arctan2(abs(u[0] * v[1] - u[1] * v[0]), u @ v)))


def geometry_hint(result):
    """只看 69 个点能推出的视角和姿势线索。点本身可能错，所以只用来和 LLM 的判断互相核对。"""
    p = _xy(result); prob = {q['id']: q['probability_within_tolerance'] for q in result['points']}
    s, h = (p['C5'] + p['C6']) / 2, (p['C11'] + p['C12']) / 2; trunk = float(np.linalg.norm(s - h)) or 1.0
    width = float(np.linalg.norm(p['C5'] - p['C6'])) / trunk; hips = float(np.linalg.norm(p['C11'] - p['C12'])) / trunk
    core = min(prob[i] for i in ('C5', 'C6', 'C11', 'C12'))
    side = 'side' if width < 0.35 else 'oblique' if width < 0.6 else 'front' if p['C5'][0] > p['C6'][0] else 'back'
    out = {'view': side, 'shoulder_width_over_trunk': round(width, 2), 'hip_width_over_trunk': round(hips, 2),
           'trunk_points_min_probability': round(core, 2), 'reliable': bool(core >= 0.5 and trunk > 40)}
    ears = (p['C3'] + p['C4']) / 2; turn = float(p['C0'][0] - ears[0]) / trunk
    out['nose_points_to'] = 'image_right' if turn > 0.08 else 'image_left' if turn < -0.08 else 'camera_or_away'
    feet = [float((p[a][0] + p[b][0]) / 2 - p[c][0]) / trunk for a, b, c in (('W17', 'W18', 'W19'), ('W20', 'W21', 'W22')) if min(prob[a] or 0, prob[c] or 0) >= 0.7]
    nose = turn if (prob['C0'] or 0) >= 0.8 else 0.0   # 鼻子和脚尖都指向同一边才算数：人会转头
    out['body_faces'] = next((n for n, k in (('image_right', 1), ('image_left', -1)) if nose * k > 0.08 and feet and max(f * k for f in feet) > 0.1 and min(f * k for f in feet) > -0.1), None)
    legs = {n: (_angle(p[a], p[b], p[c]), min(prob[b], prob[c])) for n, a, b, c in (('left', 'C11', 'C13', 'C15'), ('right', 'C12', 'C14', 'C16'))}
    thigh = {n: _angle(p[a], p[b], p[c]) for n, a, b, c in (('left', 'C5', 'C11', 'C13'), ('right', 'C6', 'C12', 'C14'))}
    out['knee_angles_deg'] = {n: round(v[0]) for n, v in legs.items()}; out['trunk_thigh_angles_deg'] = {n: round(v) for n, v in thigh.items()}
    seen = [n for n, v in legs.items() if v[1] >= 0.5]
    if not seen:
        out['posture'] = 'legs_not_clear'
    elif all(legs[n][0] > 155 and thigh[n] > 150 for n in seen):
        out['posture'] = 'legs_straight'
    elif all(thigh[n] < 140 and legs[n][0] < 150 for n in seen):
        out['posture'] = 'hips_and_knees_bent'
    else:
        out['posture'] = 'mixed'
    return out


def widen_box(result, size, box):
    """检测框没框住手脚时，按可信的身体点扩大；不需要扩大时返回 None。"""
    x, y, w, h = box; W, H = size; slack = 0.03 * max(w, h)
    pts = [(q['x'], q['y']) for q in result['points'] if q['id'][0] in 'CW' and (q['probability_within_tolerance'] or 0) >= 0.5
           and 0 <= q['x'] < W and 0 <= q['y'] < H]
    if not pts:
        return None
    x0, y0, x1, y1 = min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)
    if x0 >= x - slack and y0 >= y - slack and x1 <= x + w + slack and y1 <= y + h + slack:
        return None
    left, top = max(0.0, min(x, x0 - slack)), max(0.0, min(y, y0 - slack))
    return [left, top, min(W, max(x + w, x1 + slack)) - left, min(H, max(y + h, y1 + slack)) - top]
