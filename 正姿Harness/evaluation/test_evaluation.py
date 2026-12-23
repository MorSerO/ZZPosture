"""Offline tests for the benchmark, using a recording client and tiny arrays."""
from types import SimpleNamespace
import unittest

import numpy as np

from ablate import angle, label, score, widths
from analyze_results import paired_summary
from visual import ask, audit


class ScoreTest(unittest.TestCase):
    def test_abstention_is_not_a_true_negative(self):
        result = score(np.array([1, -1, 0, 0]), np.array([1, 1, np.nan, 0]))
        self.assertEqual((result['answered'], result['reversed'], result['false_normal']), (3, 1, 0))
        self.assertEqual(result['accuracy_given_answer'], round(2/3, 5))
        self.assertEqual(result['coverage'], .75)
        self.assertEqual(result['wrong_per_case'], .25)
        self.assertEqual(result['f1'], .5)

    def test_no_answers(self):
        result = score(np.array([1,0]), np.full(2,np.nan))
        self.assertIsNone(result['accuracy_given_answer'])
        self.assertEqual(result['coverage'],0)
        self.assertEqual(result['recall'],0)

    def test_calibration_excludes_test(self):
        data = [dict(calibration=True, truth=1, predicted=4),
                dict(calibration=False, truth=0, predicted=80)]
        self.assertEqual(widths(data),dict(range50=3,range80=3,range95=3))

    def test_angle_and_threshold(self):
        points = np.array([[0,0],[50,50]])
        self.assertEqual(angle(points,[0,1]),angle(points,[1,0]))
        self.assertEqual([label(x,1.5) for x in [-1.5,0,1.499,1.5]],[-1,0,0,1])

    def test_audit_does_not_fabricate_answers(self):
        allowed={'hips':1,'shoulders':None}
        for answer in [None, {'hips':-1,'shoulders':1}, {'hips':None,'shoulders':None}]:
            self.assertEqual(audit(answer,allowed),dict(hips=None,shoulders=None))

    def test_public_api_payload(self):
        sent={}
        def receive(**kwargs):
            sent.update(kwargs)
            choice=SimpleNamespace(message=SimpleNamespace(content='{"shoulders":true,"hips":0}'),finish_reason='stop')
            return SimpleNamespace(choices=[choice],usage=None)
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=receive)))
        output=ask(client,'model',b'fixture',[{'shoulders':[[2,3],[4,6]]}])
        self.assertIsNone(output['answer'])
        prompt=sent['messages'][0]['content'][0]['text']
        self.assertIn('[[2, 3], [4, 6]]',prompt)
        self.assertNotIn('truth',prompt)
        self.assertNotIn('allowed',prompt)

    def test_pairing_with_two_items_per_photo(self):
        truth={'shoulders':-1,'hips':1}
        case={'truth':truth,'allowed':truth,'evidence':[{},dict(shoulders=-3,hips=3)]}
        arms={arm:{'answer':truth} for arm in 'ABCDEF'}
        arms['A']={'answer':{'shoulders':None,'hips':0}}
        out=paired_summary([dict(case=case,arms=arms)])
        self.assertEqual(out['deltas']['B-A']['correct']['ci95_pp'],[100.,100.])
        self.assertEqual(out['deltas']['B-A']['wrong']['change_pp'],-50.)


if __name__=='__main__':
    unittest.main()
