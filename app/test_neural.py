"""Offline checks for timing evidence, protected edges and manual proposals."""
import unittest
import numpy as np
from crosscheck import attach,corroborates,suggestions
from neural import path,support

class NeuralTests(unittest.TestCase):
    def setUp(self):
        self.r=dict(start=1.,end=1.4,text='day',cue=1,index=0)
        self.e=dict(ctc=[1,1.55],vocal=[1,1.56],mix=[1,1.54])
    def run_check(self):
        result=dict(words=[self.r])
        attach(result,dict(device='cpu',rows=[self.e]))
        return result['neural']
    def test_monotonic(self):
        self.assertEqual(path(np.array([[2,0],[4,0],[0,6]])),[0,2])
        self.assertFalse(path(np.zeros((1,2))))
    def test_missing(self):
        self.e['vocal']=None
        self.assertEqual(self.run_check()['compared'],0)
        self.assertFalse(corroborates(self.e,'end',1.4,1.55))
    def test_manual(self):
        self.assertEqual(self.run_check()['conflict'],1)
        options=list(suggestions(self.r,[('end',[(self.r,'end')])]))
        self.assertEqual(options[0]['new'],1.55)
        self.assertFalse(options[0]['auto'])
        self.r['end']=1.55
        self.assertEqual(self.run_check()['agreed'],1)
    def test_mix_disagrees(self):
        self.e['mix']=[1,1.28]
        self.run_check()
        self.assertFalse(list(suggestions(self.r,[('end',[(self.r,'end')])])))
    def test_wrong_direction(self):
        self.e['vocal']=[1,1.2]
        self.assertEqual(self.run_check()['conflict'],0)
    def test_window(self):
        import test_precision
        f=test_precision.PrecisionTests()
        f.setUp()
        self.assertTrue(f.plan()[0]['auto'])
        f.fits[0][0][0]['clipEnd']=True
        self.assertFalse(f.plan())
    def test_phone_unknown(self):
        self.assertIsNone(support(np.zeros((3,42)),dict(phones=[dict(phone='?',start=0,end=.1)])))
