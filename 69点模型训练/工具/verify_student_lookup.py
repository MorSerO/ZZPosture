"""Exercise the student dataloader and compare old/new label reads on real examples."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'code'))
from pose69train.common import configuration, db_connect
from pose69train.cooperation import connect_ro
from pose69train.data import Index, Loader
from pose69train.storage import Budget


def main():
    source = Path(sys.argv[1])
    families = {'coco2017', 'gpa', 'openimages'}
    config = configuration(root / 'config.json')
    budget = Budget(config)
    with closing(connect_ro(source / 'cache.sqlite')) as cache:
        cached = {key: (path, digest) for key, path, digest in cache.execute(
            "SELECT c.key, c.path, o.raw_sha FROM cache c JOIN origins o ON c.key=o.key "
            "WHERE c.kind='image' AND c.state='ready'") if (source / path).is_file()}
    previous = {'__name__': 'pose69train.data_before', '__package__': 'pose69train'}
    exec(compile((root / 'data_before.py').read_bytes(), 'data_before.py', 'exec'), previous)
    index, original = Index(config), previous['Index'](config)
    try:
        selected = {}
        for (payload,) in index.db.execute("SELECT payload FROM samples WHERE role='train'"):
            sample = json.loads(payload)
            family = sample['source_family']
            if family in selected:
                continue
            uri = sample['image_uri']
            key = hashlib.sha256(uri.encode()).hexdigest()
            if family == 'gpa' and Path(uri).is_file():
                selected[family] = sample
            elif key in cached:
                rel, raw_sha = cached[key]
                target = budget.root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                budget.reserve_cache(key, target, 'image', (source / rel).stat().st_size)
                shutil.copyfile(source / rel, target)
                with db_connect(budget.db_path) as cache:
                    cache.execute('INSERT OR IGNORE INTO origins VALUES (?, ?)', (key, raw_sha))
                budget.touch(key, raw_sha)
                selected[family] = sample
            if set(selected) == families:
                break
        assert set(selected) == families, (families, set(selected))
        loader = Loader(index, config, [384, 288], distill=True)
        details = {}
        for family, sample in sorted(selected.items()):
            item = loader.load(sample)
            row = {**sample, 'resolved_bbox': item['bbox'].tolist()}
            old = original.labels(row)
            new = index.labels(row)
            assert all(np.array_equal(before, after) for before, after in zip(old, new, strict=True))
            assert item['pixels'].shape == (3, 384, 288) and item['points'].shape == (69, 2)
            assert np.isfinite(item['pixels']).all() and np.isfinite(item['points']).all()
            assert item['weights'].any()
            details[family] = {'gt_points': int(item['gt_mask'].sum()), 'pseudo_points': int(item['pseudo_mask'].sum())}
        sql, teachers = index._teacher_lookup
        plan = index.db.execute('EXPLAIN QUERY PLAN ' + sql, (*teachers, selected['gpa']['sample_id'])).fetchone()[-1]
        assert 'teacher=? AND id=?' in plan
        print(json.dumps({'inputs_by_source': details, 'student_input_shape': [3, 384, 288],
                          'labels_match_previous_loader': True, 'lookup_plan': plan}), flush=True)
    finally:
        index.close()
        original.close()


if __name__ == '__main__':
    main()
