"""Conservative pooling of comparable observations from one capture session."""
from collections import defaultdict


def combine(session, rows):
    """Keep each original observation, and derive one decision per comparable item."""
    if len({row['photo'] for row in rows}) < 2:
        return rows
    if not session.same_person:
        # Multi-person sessions may still be inspected, but have no shared plan.
        return [{**r, 'state': 'separate', 'says': '未确认同人同次，请分开分析'} for r in rows]
    groups = defaultdict(list)
    for row in rows:
        scene = session.photos[row['photo']].scene
        view = scene['view']
        plane = 'frontal' if view in ('front', 'back') else view
        # Different sides of the body are not interchangeable for unilateral items.
        measure = row['measure']
        if row['item'] in ('knee_left','knee_right'):
            measure = row['item']
        elif view == 'side' and scene.get('mirrored') and measure.endswith(('_left','_right')):
            stem, side = measure.rsplit('_',1)
            measure = stem + ('_right' if side=='left' else '_left')
        groups[scene['posture'], plane, row['item'], measure].append(row)
    return [_resolve(group) for group in groups.values()]


def _resolve(group):
    if len(group) == 1:
        return group[0]
    refs = [r['photo'] + '.' + r['measure'] for r in group]
    decisive = [r for r in group if r['state'] in ('off', 'merged', 'ok') and r.get('sure') != 'possible']
    if any(r['state'] == 'off' and r['amount'] >= 2 for r in decisive):   # 一张说有些或明显、一张说到不了“有些”，也是矛盾
        decisive += [r for r in group if r['state'] == 'fine']
    levels = [decisive] + [[r for r in group if r['state'] == state] for state in ('possible', 'fine', 'uncertain')]
    candidates = next((rows for rows in levels if rows), group)
    directions = {('ok', '') if r['state'] in ('ok', 'fine') else (r['way'], r['side']) for r in candidates if 'way' in r or r['state'] in ('ok', 'fine')}
    if len(directions) > 1:
        row = group[0]
        return {**{k: row[k] for k in ('photo', 'item', 'measure', 'part', 'name')},
                'state': 'conflict', 'refs': refs, 'says': '多张照片判断冲突，请核对镜像、站姿和遮挡，暂不判断方向'}
    # Prefer the strongest reading, never shrink its interval on repeated photos.
    winner = max(candidates, key=lambda r: (r['state'] == 'off', r.get('rank', 0)))
    if winner['state'] in ('uncertain', 'lost'):
        note = '缺少确定结论'
    else:
        note = '仅一张照片支持' if len(candidates) == 1 else f'{len(candidates)} 张照片一致'
    return {**winner, 'refs': refs, 'support': note}


def blocked_refs(session, rows):
    # A clear view must not make the weak view itself eligible as a citation.
    blocked = {f"{key}.{c['measure']}" for key, photo in session.photos.items()
               for c in photo.checkup or [] if c['state'] in ('uncertain', 'lost')}
    for row in rows:
        if row['state'] in ('conflict', 'separate'):
            blocked.update(row.get('refs', [row['photo'] + '.' + row['measure']]))
    return blocked
