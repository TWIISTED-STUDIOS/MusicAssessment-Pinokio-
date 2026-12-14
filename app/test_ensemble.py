"""Regression checks for repeatability, missing evidence and audio pauses."""
import unittest
import numpy as np
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from test_sync import word
from ensemble import stable,eligible,representative,listening_queue,extra_fits
from consensus_timing import pauses

class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.analysis=(np.full(300,-10),np.ones(300,bool),-40)
        self.row=dict(cue=1,index=0,text='day',delivery='Regular',flags=['End uncertain'],review=False,
                      neural=dict(status='Supported',phraseStatus='Corroborated',mixSupports=True))

    def test_uses_real_central_fit(self):
        a=word()
        self.assertIs(representative([word(.98,1.38),a,word(1.4,1.8)]),a)
        self.assertIsNone(representative([a,None,a]))

    def test_both_groups_must_survive_dropped_pair(self):
        samples=[word() for _ in range(10)]
        self.assertTrue(stable(word(),samples,self.analysis,False))
        samples[2]=samples[5]=None
        self.assertFalse(stable(word(),samples,self.analysis,False))

    def test_clipped_representatives(self):
        self.assertFalse(stable(word(),[dict(word(),clipEnd=True)]*10,self.analysis,False))

    def test_conflict_and_circular_support(self):
        self.assertTrue(eligible(self.row))
        for change in (dict(recovered=True),dict(sustain=True),dict(mixSupports=False),
                       dict(status='Check timing'),dict(phraseStatus='Unavailable')):
            self.assertFalse(eligible(dict(self.row,neural={**self.row['neural'],**change})))
        self.assertFalse(eligible(dict(self.row,window=['start'])))
        self.assertFalse(eligible(dict(self.row,review=True)))

    def test_line_queue_includes_conflicts_even_if_strict_passed(self):
        rows=[self.row,dict(self.row,index=1,secondOpinion=True),
              dict(self.row,cue=2,flags=[],neural=dict(status='Check timing')),
              dict(self.row,cue=2,index=1)]
        queue=listening_queue(dict(cues=[word(),word(2,2.3)],sync=dict(words=rows)))
        self.assertEqual([r['cue'] for r in queue],[2,1])
        self.assertEqual([len(r['words']) for r in queue],[2,1])

    @patch('ensemble.refit',return_value=[[]])
    def test_cache_reuse_and_invalidation(self,refit):
        with TemporaryDirectory() as path:
            d=Path(path)
            (d/'vocals.wav').touch()
            p=dict(cues=[word()])
            for _ in range(2):extra_fits(d,p,[0],print)
            self.assertEqual(refit.call_count,1)
            p['cues'][0]['end']=1.39
            extra_fits(d,p,[0],print)
            self.assertEqual(refit.call_count,2)

class PauseTests(unittest.TestCase):
    def setUp(self):
        def row(i,a,b):
            return dict(cue=1,index=i,text='day',start=a,end=b,delivery='Regular',
                        neural={k:[a,b] for k in ('ctc','vocal','mix','qwen')})
        self.left=row(0,.1,.4)
        self.left['end']=.55
        self.right=row(1,.55,.85)
        self.y=np.full(16000,.1)
        self.y[6400:8800]=0

    def candidates(self):
        return list(pauses(self.left,[('end',[(self.left,'end'),(self.right,'start')])],self.y))

    def test_shortens_only_one_word(self):
        item,=self.candidates()
        self.assertEqual(item['edges'],[[0,'end']])
        self.assertEqual(item['new'],.4)

    def test_reject_music_or_silence(self):
        for v in (.1,0):
            self.y.fill(v)
            self.assertFalse(self.candidates())

    def test_held_note_and_missing_model(self):
        self.left['neural']['sustain']=True
        self.assertFalse(self.candidates())
        self.left['neural']['sustain']=False
        self.right['neural']['qwen']=None
        self.assertFalse(self.candidates())
