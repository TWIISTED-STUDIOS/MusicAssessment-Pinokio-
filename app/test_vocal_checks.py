"""Synthetic checks for direct TXT review."""
import unittest
import numpy as np
from vocal_checks import prepare,backing,repeat,confidence,accept_repeats
from performance import Run

class VocalReview(unittest.TestCase):
    def test_truncated_filename(self):
        rows=['Title: Example','Evening light over the river','Sing the tune again']
        self.assertEqual(prepare(rows,'Evening light over the riv'),(rows[2:],rows[:2]))
        self.assertEqual(prepare(rows,'Evening light over the riv',False),(rows,[]))

    def test_sung_title(self):
        rows=['Come home','I remember you','Come home']
        self.assertEqual(prepare(rows,'Come home'),(rows,[]))

    def test_repeat_and_split(self):
        c=dict(start=0,end=3,text='Come home',role='Voice A')
        event=repeat(c,3,np.r_[np.ones(10),np.zeros(10),np.ones(10)],lambda a,b:'come home')
        self.assertIsNotNone(event)
        p=dict(cues=[c],duration=4,vocalEvents=[dict(kind='Possible missing repeat',**event)])
        accept_repeats(p,{0})
        self.assertEqual([(r['start'],r['end'])for r in p['cues']],[(0,1),(2,3)])
        self.assertEqual(p['directLyrics'],['Come home']*2)
        self.assertEqual(p['vocalEvents'],[])

    def test_no_repeat_with_continuous_note(self):
        c=dict(start=0,end=3,text='Come home')
        self.assertIsNone(repeat(c,3,np.ones(30),lambda a,b:'come home'))

    def test_missing_time_limits_confidence(self):
        c=dict(start=0,end=1,text='Come home',agreement=1)
        self.assertEqual(confidence(c),0)
        del c['agreement']
        self.assertIsNone(confidence(c))

    def test_multiple_pitches(self):
        t=np.arange(16000)/16000
        def tone(f):return sum(np.sin(2*np.pi*f*k*t)/k for k in (1,2,3))
        self.assertFalse(backing(tone(190)))
        self.assertTrue(backing(tone(190)+tone(248)))
        self.assertFalse(backing(np.zeros_like(t)))

    def test_cpu_measurement(self):
        result=Run('cpu','test').finish()
        self.assertGreaterEqual(result['seconds'],0)
        self.assertNotIn('meanGpuPercent',result)
