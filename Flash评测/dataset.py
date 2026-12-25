"""COCO val2017, same within-image person order as PR #1."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

POINTS = 'nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder'.split()


def people(data):
    data = Path(data)
    ids = [int(v) for v in (data/'ids.txt').read_text().splitlines()]
    canonical = ''.join(f'{v:012d}\n' for v in ids).encode()
    assert hashlib.sha256(canonical).hexdigest() == 'c97d90e16573cdb9ba8c0ce8f144b0545cc300f5e56dc7c7a038dc385f5a2994'
    assert len(set(ids)) == len(ids) == 1000
    by_id = defaultdict(list)
    doc = json.loads((data/'person_keypoints_val2017.json').read_text(encoding='utf8'))
    for a in doc['annotations']:
        if not a['iscrowd'] and a['num_keypoints'] > 0 and min(a['bbox'][2:]) > 0:
            by_id[a['image_id']].append(a)
    rows = {}
    for i in sorted(ids):
        for j, a in enumerate(by_id[i]):
            rows[i, j] = a
    assert len(rows) == 2833
    return rows


def image_path(data, key):
    return Path(data)/'val2017'/f'{key[0]:012d}.jpg'
