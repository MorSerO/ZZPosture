"""Decision regression tests. Only geometry and fixed landmarks are used."""
import unittest
from unittest.mock import patch

from helpers import do, empty, prepare, session
from posture_harness import checkup, knowledge, measures, report

ITEM = knowledge.table('checkup')['items']['shoulders']


def decision(value, r95, r80):
    return checkup.classify(ITEM, dict(value=value, range95=r95, range80=r80,
                                       raw_direction='本人左侧较低'), {})['state']


class Interval(unittest.TestCase):
    def test_normal_requires_equivalence(self):
        self.assertEqual(decision(0.3, 0.5, 0.3), 'ok')
        self.assertEqual(decision(0.3, 1.2, 0.7), 'uncertain')
        self.assertEqual(decision(0, 5, 3), 'uncertain')

    def test_boundary_and_missing(self):
        for args in [(3,7,4), (8,None,None), (8,5,6), (5,5,3.5)]:
            self.assertEqual(decision(*args), 'uncertain')
        self.assertEqual(decision(5,4,2), 'possible')
        self.assertEqual(decision(5,1,.6), 'off')

    def test_missing_side_reference(self):
        with patch.object(checkup,'_row',return_value=None):
            row=checkup.classify({'mode':'others', 'ok':'参考范围内'},dict(measure='trunk_axis',signed=0,range95=1,range80=.5),{})
            self.assertEqual(row['state'],'uncertain')

    def test_mirror_front_and_back(self):
        for view, mirror, value, expected in [('front',False,10,'左'), ('back',False,-10,'左'), ('front',True,-10,'左')]:
            _,direction=measures.read('shoulder_line',value,dict(view=view,mirrored=mirror),{})
            self.assertIn('本人'+expected,direction)

    def test_uncertainty_does_not_produce_normal_statement(self):
        s=session(halfwidth=10)
        prepare(s)
        do(s,'check_posture',photo='photo1')
        text=report.markdown(s,empty(s))
        self.assertIn('证据不足',text)
        self.assertNotIn('两肩一样高',text)
        self.assertTrue(report.check(s,empty(s,summary='两肩一样高。')))
        self.assertTrue(report.check(s,empty(s,summary='左肩明显偏高。')))
        self.assertNotIn('没有比较明显的歪斜',text)
        self.assertTrue(report.check(s,empty(s, findings=[dict(measure='photo1.shoulder_line',text='明显')])))


class Views(unittest.TestCase):
    def pair(self, reverse=True):
        s=session(photos=2,same_person=True,points={'C5':(250,150)},halfwidth=1)
        for key in s.photos:
            if key=='photo2' and reverse:
                s.engine.points['C5']=(250,110)
            prepare(s,key)
            do(s,'check_posture',photo=key)
        return s

    def test_opposing_views(self):
        s=self.pair()
        row=next(c for c in checkup.found(s) if c['item']=='shoulders')
        self.assertEqual(row['state'],'conflict')
        self.assertNotIn('photo1.shoulder_line', report.must_mention(s))
        self.assertNotIn('photo2.shoulder_line', report.must_mention(s))
        self.assertFalse(any('高低肩' in name for names in checkup.choices(s).values() for name in names))
        self.assertTrue(report.check(s,empty(s,summary='左肩低。')))
        text=report.markdown(s,empty(s))
        self.assertIn('冲突',text)
        self.assertNotIn('颈侧拉伸多拉偏高',text)
        self.assertNotIn('左肩低',text)

    def test_same_direction_counted_once(self):
        s=self.pair(False)
        matches=[c for c in checkup.found(s) if c['item']=='shoulders']
        self.assertEqual(len(matches),1)
        self.assertEqual(matches[0]['support'],'2 张照片一致')
        self.assertEqual(len(checkup.found(s,{'photo2'})),len(s.photos['photo1'].checkup))

    def test_reversed_mirror_knee_label(self):
        s=session(points={'C13': (205,360)},halfwidth=.5)
        prepare(s,mirrored=True)
        do(s,'check_posture',photo='photo1')
        knee=next(r for r in s.photos['photo1'].checkup if r['item']=='knee_right')
        self.assertEqual(knee['measure'],'knee_offset_left')
        self.assertIn('右膝',knee['says'])

    def test_unconfirmed_mirror(self):
        s=session(points={'C5': (250,150)},halfwidth=.5)
        prepare(s,mirrored=None)
        do(s,'check_posture',photo='photo1')
        row=next(r for r in s.photos['photo1'].checkup if r['item']=='shoulders')
        self.assertEqual(row['state'],'uncertain')
        self.assertNotIn('train',row)

    def test_different_people(self):
        s=self.pair()
        s.same_person=False
        self.assertEqual(checkup.off(s),[])
        self.assertTrue(report.check(s,empty(s)))

    def test_weak_observation_does_not_outvote_clear_observation(self):
        s=self.pair()
        second=next(r for r in s.photos['photo2'].checkup if r['item']=='shoulders')
        second['state']='uncertain'
        c=next(r for r in checkup.found(s) if r['item']=='shoulders')
        self.assertEqual((c['state'],c['support']),('off','仅一张照片支持'))

    def test_distinct_pose_and_view(self):
        s=self.pair()
        s.photos['photo2'].scene['posture']='sitting'
        self.assertEqual(len([c for c in checkup.found(s) if c['item']=='shoulders']),2)
        s.photos['photo2'].scene.update(posture='standing',view='side')
        self.assertEqual(len([c for c in checkup.found(s) if c['item']=='shoulders']),2)

    def test_rejected_point_invalidates_old_finding(self):
        s=self.pair(False)
        p=s.photos['photo1']
        p.viewed.add('C5')
        result,failed=do(s,'reject_points',photo='photo1',points=['C5'],reason='肩点落在了背景上')
        self.assertFalse(failed,result)
        self.assertEqual(next(r for r in p.checkup if r['item']=='shoulders')['state'],'lost')
