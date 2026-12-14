"""Offline regression checks for direct English alignment and decoder progress."""
import unittest
import numpy as np
from timing import direct_cues
from pipeline import whisper_pass

class DirectTests(unittest.TestCase):
    def test_repeated_line_order(self):
        scores=np.full((80,4),-20,dtype=np.float32)
        scores[:,0]=0
        for i,k in enumerate([2,3,1,2,3,1,2,3]):
            scores[4+9*i,k]=10
        cues=direct_cues(['Go go','Go'],scores,'-|GO',1.6)
        self.assertEqual([len(c['words']) for c in cues],[2,1])
        self.assertLessEqual(cues[0]['end'],cues[1]['start'])
        self.assertTrue(all(w['method']=='Wav2Vec2 CTC' for c in cues for w in c['words']))

    def test_too_short(self):
        with self.assertRaises(ValueError):
            direct_cues(['Go go go'],np.zeros((3,4),dtype=np.float32),'-|GO',.06)

    def test_progress_cleanup(self):
        import torch
        class MockModel:
            decoder=torch.nn.Identity()
            device='cuda:0'
            def transcribe(self,audio):
                for _ in range(26):self.decoder(audio)
                raise RuntimeError('interrupted')
        model=MockModel()
        log=[]
        with self.assertRaises(RuntimeError):
            whisper_pass(model,torch.tensor([1]),log.append,'Test')
        self.assertEqual(log,['Test · CUDA:0 · decoder step 1','Test · CUDA:0 · decoder step 25'])
        self.assertFalse(model.decoder._forward_hooks)
