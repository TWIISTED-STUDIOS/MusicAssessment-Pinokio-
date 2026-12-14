import unittest
import numpy as np
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from test_sync import word
from precision import proposals,move,repair_precision

class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.p=dict(tracks={'vocals':{}},cues=[dict(start=.8,end=2,text='day day',words=[word(),word(1.4,2)])])
        self.r=dict(source='vocals',voiceSuggestions=[],backing=[],words=[dict(cue=1,index=j,review=True,refits=2,flags=[flag]) for j,flag in enumerate(['End early','Start late'])])
        self.fits=[[[word(1,1.5),word(1.5,2)] for _ in range(2)]]
        self.y=np.zeros(48000)
        self.y[24000:]=np.sin(np.arange(24000)/10)
    def plan(self):
        return proposals(self.p,self.r,self.fits,self.y)
    def test_link(self):
        item,=self.plan()
        self.assertTrue(item['auto'])
        c=self.p['cues'][0]
        self.assertTrue(move(c,item,self.fits[0]))
        self.assertEqual(c['words'],[word(1,1.5),word(1.5,2)])
    def test_no_energy(self):
        self.y[:]=0
        self.assertFalse(self.plan()[0]['auto'])
    def test_conflicting_neighbour(self):
        self.fits[0][0][1]=word(1.6,2)
        self.assertFalse(self.plan())
    def test_protected(self):
        for key in ('precisionEdited','timingEdited','reviewed','shiftWarning','edited'):
            self.p['cues'][0][key]=True
            self.assertFalse(self.plan())
            del self.p['cues'][0][key]
        self.r['source']='mix'
        self.assertFalse(self.plan())
    def test_collision(self):
        self.p['cues'][0]['words'][1]=word(1.45,2)
        self.r['words'][1].update(review=False,flags=[])
        self.assertFalse(self.plan())
    def test_stale_cache(self):
        self.p['sync']=self.r
        original=deepcopy(self.p)
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):repair_precision(Path(folder),self.p,'auto')
        self.assertEqual(original,self.p)
