"""Offline regression tests using synthetic timing data only."""
import unittest
from repair import audit, gaps, trim, agreement
from reference import apply_report
import io,zipfile,json

def project(levels,cues):
    return dict(duration=len(levels)/10,cues=cues,tracks={'vocals':{'levels':levels}})

class TestRepair(unittest.TestCase):
    def test_missing_middle(self):
        p=project([-22]*320,[dict(start=0,end=1.4,text='opening'),dict(start=30,end=32,text='end')])
        self.assertEqual(gaps(p),[(1.4,30)])
        audit(p)
        self.assertIn('Vocal energy without lyrics',[row['reason'] for row in p['quality']['flags']])
        p['tracks']['vocals']['levels'][14:300]=[-70]*286
        self.assertEqual(gaps(p),[])

    def test_pause(self):
        ws=[dict(start=a,end=b,text=t) for a,b,t in [(0,.5,'one'),(.5,1,'two'),(1,4.5,'three'),(4.5,5,'four')]]
        p=project([-22]*10+[-70]*30+[-22]*10,[dict(start=0,end=5,role='A',words=ws,text='one two three four')])
        trim(p)
        self.assertEqual([(c['start'],c['end'],c['text']) for c in p['cues']],[(0,1,'one two'),(4,5,'three four')])

    def test_mismatch(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:z.writestr('logs/hashes.log','a'*64+'  input.wav')
        p={'sourceHash':'b'*64}
        with self.assertRaisesRegex(ValueError,'different audio'):apply_report(p,buf)
        self.assertNotIn('cues',p)

    def test_independent_spelling(self):
        self.assertEqual(agreement('Hi, there!','HI THERE'),1)


class TestTiming(unittest.TestCase):
    def test_silence_requires_independent_evidence(self):
        from timing import clean
        p=project([-20]*10+[-75]*30,[dict(start=i,end=i+1,text='sound',edited=i==2) for i in range(4)])
        clean(p,lambda a,b:'voice' if a==1 else '')
        self.assertEqual([c['start'] for c in p['cues']],[0,1,2])
        self.assertEqual(p['suppressed'][0]['start'],3)

    def test_repeated_words_get_separate_spans(self):
        import numpy as np
        from timing import anchors
        labels='-|GO'
        scores=np.full((30,4),-20,dtype='float32')
        scores[:,0]=0
        for i,k in enumerate([2,3,1,2,3]):scores[3+5*i,k]=10
        ws=anchors(scores,labels,0,.6,['go','go'])
        self.assertEqual(len(ws),2)
        self.assertLessEqual(ws[0]['end'],ws[1]['start'])

    def test_repeated_line_is_only_a_suggestion(self):
        from arrangement import suggestions
        cues=[dict(start=i*20,end=i*20+3,text='we can '+verb+' this now') for i,verb in enumerate(['take','make','make'])]
        self.assertEqual(suggestions(cues)[0]['text'],'we can make this now')
        self.assertEqual(cues[0]['text'],'we can take this now')

    def test_partial_alignment(self):
        p=project([-20]*10,[dict(start=0,end=1,text='hello friend',words=[
            dict(text='hello',start=0,end=.5,phones=[dict(phone='HH',start=0,end=.2)]),dict(text='friend',start=.5,end=1)])])
        audit(p)
        self.assertEqual(p['quality']['covered'],1)
        self.assertEqual(p['aligned'],0)
if __name__=='__main__':unittest.main()
