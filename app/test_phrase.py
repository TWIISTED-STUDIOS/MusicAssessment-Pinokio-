import unittest
import numpy as np
from consensus_timing import weighted,variants,summarize,sustain
from phrase import valid_pairs,windows
from test_sync import word

class PhraseTests(unittest.TestCase):
    def setUp(self):
        self.w=dict(cue=1,index=0,**word())
        self.w['neural']=dict(vowels=[],status='Mixed',ctc=[1,1.51],mix=[1,1.5],
                              qwen=[1,1.52],vocal=[1,1.5])
    def plan(self):
        return list(weighted(self.w,[('end',[(self.w,'end')])]))
    def test_three_models(self):
        x,=self.plan()
        self.assertTrue(x['auto'])
        self.assertAlmostEqual(x['new'],1.51,delta=.002)
    def test_held(self):
        self.w['neural']['sustain']=True
        self.assertFalse(self.plan()[0]['auto'])
    def test_window_edge(self):
        self.w['window']=['end']
        self.assertFalse(self.plan()[0]['auto'])
    def test_disagree(self):
        self.w['neural']['qwen']=[1,1.2]
        self.assertFalse(self.plan())
    def test_missing(self):
        self.w['neural']['qwen']=None
        self.assertFalse(self.plan())
        r=dict(words=[self.w],neural={})
        summarize(r)
        self.assertEqual(r['neural']['phrase']['compared'],0)
    def test_bounds(self):
        self.assertEqual(valid_pairs([[.1,.1],[.2,.6],[.5,.7],[.8,.9],[1,3]],2),[None,None,None,[.8,.9],None])
    def test_repeat_groups(self):
        cues=[dict(text='day',start=i,end=i+.5,words=[word(i,i+.5)]) for i in [0,1,2,8]]
        groups=list(windows(cues,9))
        self.assertEqual([g[0] for g in groups],[[0,1,2],[3]])
        self.assertEqual(groups[0][1],0)
        self.assertEqual(groups[-1][2],8.75)
    def test_variant_and_sustain(self):
        p=np.zeros((200,42))
        p[:,8]=.9
        v=variants(p,self.w,[word(phone='IY')])
        self.assertEqual(v['selected'],'IY')
        self.w['phones'][0]['voicedPct']=80
        self.assertTrue(sustain(p,self.w))
        self.w['phones'][0]['voicedPct']=10
        self.assertFalse(sustain(p,self.w))
    def test_clipped_saved_fit_without_vowels(self):
        self.w['neural'].pop('vowels')
        self.w['delivery']='Held vowel'
        self.assertFalse(self.plan()[0]['auto'])
    def test_rollback_guard(self):
        import json,hashlib,tempfile
        import soundfile as sf
        from pathlib import Path
        from copy import deepcopy
        from unittest.mock import patch
        from precision import repair_precision
        option=self.plan()[0]
        r=dict(words=[self.w],source='vocals',proposals=[option],ready=1,stable=1,
               neural=dict(agreed=1,phrase=dict(compared=1)))
        self.w['neural']['phraseStatus']='Corroborated'
        p=dict(duration=2,cues=[dict(text='day',start=.9,end=1.7,words=[word()])],sync=r)
        with tempfile.TemporaryDirectory() as name:
            d=Path(name)
            sf.write(d/'vocals.wav',np.zeros((96000,2)),48000)
            data=json.dumps([[]]).encode()
            (d/'sync-fits.json').write_bytes(data)
            r['fitHash']=hashlib.sha256(data).hexdigest()
            original=deepcopy(p)
            bad=deepcopy(r)
            bad['words'][0]['neural']['phraseStatus']='Review'
            with patch('precision.proposals',return_value=[option]),patch('sync_check.compute',return_value=bad):
                with self.assertRaisesRegex(ValueError,'lost phrase support'):
                    repair_precision(d,p,'auto')
            self.assertEqual(p,original)
    def test_no_gain(self):
        from consensus_timing import improves
        self.w['neural']['status']='Supported'
        self.assertFalse(improves([(self.w,'end')],self.plan()[0]))
