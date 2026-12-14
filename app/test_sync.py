"""Offline tests of timing, singing and editing with synthetic boundaries."""
import unittest
import numpy as np
from copy import deepcopy
from sync_check import word_check,compute,adjust,voice_review

def word(a=1,b=1.4,phone='EY'):
    return dict(start=a,end=b,text='day',phones=[dict(start=a,end=b,phone=phone)])

def check(main,alts,voiced=True,rapid=False):
    return word_check(main,alts,np.full(300,-12),np.full(300,voiced),-42,rapid)

class SyncTests(unittest.TestCase):
    def test_known_early_and_late(self):
        for lag,reason in ((.18,'early'),(-.18,'late')):
            c=check(word(),[word(1+lag,1.4+lag)]*2)
            self.assertIn('Start '+reason,c['flags'])
            self.assertEqual(c['startDeltaMs'],round(1000*lag))
            self.assertTrue(c['review'])

    def test_conflicting_offsets(self):
        c=check(word(),[word(.8,1.4),word(1.16,1.4)])
        self.assertIn('Start uncertain',c['flags'])
        self.assertFalse(c['review'])

    def test_single_fit_cannot_suggest_move(self):
        c=check(word(),[word(1.3,1.7)])
        self.assertFalse(c['review'])
        self.assertIn('One refit only',c['flags'])

    def test_missing_support(self):
        c=check(word(),[])
        self.assertIsNone(c['phones'][0]['support'])
        self.assertIsNone(c['endDeltaMs'])

    def test_hold_and_rapid(self):
        fits=[word(1,1.52)]*2
        self.assertNotIn('End early',check(word(),fits)['flags'])
        self.assertIn('End early',check(word(),fits,False)['flags'])
        self.assertIn('Start early',check(word(1,1.2),[word(1.06,1.2)]*2,True,True)['flags'])

    def test_empty_evidence(self):
        p=dict(cues=[dict(text='day',start=1,end=1.4,words=[word()])],tracks={})
        r=compute(p,[[]],np.zeros(32000))
        self.assertIsNone(r['lyricAgreement'])
        self.assertIsNone(r['timing'])
        self.assertEqual(r['readiness'],0)

    def test_edit(self):
        p=dict(cues=[dict(text='day day',start=1,end=2,words=[word(),word(1.4,2)])],duration=4,sync={'test':1})
        change=dict(cue=1,index=0,phone=0,edge='end',time=1.42)
        before=deepcopy(p)
        with self.assertRaises(ValueError):adjust(p,[change,{**change,'time':.97}])
        self.assertEqual(p,before)
        adjust(p,[change])
        self.assertNotIn('sync',p)
        self.assertEqual(p['cues'][0]['words'][1]['phones'][0]['start'],1.42)

    def test_protected(self):
        with self.assertRaises(ValueError):adjust(dict(transcript='Reviewed'),[{}])

    def test_voice_holdout(self):
        cues=[dict(start=2*i,end=2*i+1.8,role='Voice A' if i<4 else 'Voice B',voiceMargin=.2)for i in range(8)]
        y=np.sin(np.arange(16*16000)*.1)
        vec=iter([np.array(v) for v in [[0,1]]+[[1,0]]*3+[[0,1]]*4])
        suggestions,_=voice_review(cues,y,lambda x:next(vec))
        self.assertEqual([(s['cue'],s['suggested']) for s in suggestions],[(1,'Voice B')])
        self.assertEqual(cues[0]['role'],'Voice A')
