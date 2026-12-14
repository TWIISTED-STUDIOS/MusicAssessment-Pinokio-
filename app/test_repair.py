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

if __name__=='__main__':unittest.main()
