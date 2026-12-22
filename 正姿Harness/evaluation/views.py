"""Factorial policy test. Pairs are constructed, not observations of repeated captures."""
from itertools import product
from types import SimpleNamespace

from posture_harness import checkup, knowledge, measures


def observation(key, view, mirrored, expected_side, kind):
    # For a front photo without mirroring, image right is the person's left.
    right = (expected_side == '左') ^ (view == 'back') ^ mirrored
    name = knowledge.table('checkup')['items'][key]['measure']
    scene = dict(view=view, posture='standing', mirrored=mirrored)
    raw = (8 if right else -8) if kind != 'level' else 0
    value, direction = measures.read(name, raw, scene, {})
    width = 12 if kind == 'weak' else 0.5
    row = dict(value=value, raw_direction=direction, range95=width, range80=width*.75)
    item = knowledge.table('checkup')['items'][key]
    result = checkup.classify(item, row, scene)
    result.update(item=key, name=item['name'], part=item['part'], measure=name)
    if result['state']=='off':
        result.update(side=direction[2],rank=3,train=['example'],says=direction)
    return SimpleNamespace(scene=scene,checkup=[result],conflict=None)


def study():
    results = []
    for key,side,first,second,ma,mb,case in product(
            ['shoulders','hips'], '左右', ['front','back'], ['front','back'],
            [False,True], [False,True], ['agree','opposite','weak','level','separate']):
        other = ('左' if side=='右' else '右') if case in ('opposite','weak') else side
        photos = {'photo1':observation(key,first,ma,side,'clear'),
                  'photo2':observation(key,second,mb,other,case)}
        s = SimpleNamespace(photos=photos, same_person=case!='separate')
        combined = checkup.found(s)
        expected = {'opposite':'conflict','level':'conflict','separate':'separate'}.get(case,'off')
        ok = all(row['state']==expected for row in combined)
        if expected=='off':
            ok = ok and len(combined)==1 and combined[0]['side']==side
        else:
            ok = ok and not checkup.off(s) and 'example' not in checkup.choices(s)
        reverse = SimpleNamespace(photos=dict(reversed(list(photos.items()))),same_person=s.same_person)
        outcomes = lambda session: sorted((r['state'],r.get('side','')) for r in checkup.found(session))
        ok = ok and outcomes(s)==outcomes(reverse)
        results.append(dict(item=key,side=side,views=[first,second],mirrored=[ma,mb],case=case,
                            passed=ok,observed=outcomes(s)))
    return results
