"""Synthetic, offline V4 tests."""
import unittest
from consensus import apply_choices,compare,decisions,guide,stream
from collections import defaultdict

def track():
    return dict(transcript='large-v3',cues=[dict(start=i*3,end=i*3+2,role='Voice A',text=text)
        for i,text in enumerate(['Blue on the river','Left in the rain','Blue on the river'])])

class ConsensusTests(unittest.TestCase):
    def test_guide_keeps_only_exact_timing(self):
        p=track()
        for c in p['cues']:
            c['words']=[dict(text=t,start=c['start']+j*.5,end=c['start']+(j+1)*.5,
                             phones=[dict(phone='AH',start=c['start']+j*.5,end=c['start']+(j+1)*.5)])
                        for j,t in enumerate(c['text'].split())]
        first=p['cues'][0]['words']
        guide(p,"Blue on the river\nLeft in the snow\nBlue on the river")
        self.assertEqual(p['cues'][0]['words'],first)
        self.assertNotIn('words',p['cues'][1])

    def test_time_guard(self):
        p=track()
        rows=stream(p['cues'])
        p['cues'][1]['text']='Left in the snow'
        votes=defaultdict(set)
        compare(rows,stream(p['cues']),'model',votes,2)
        self.assertEqual(list(votes),[(1,3,4,('snow',))])
        p['cues'][1].update(start=70,end=72)
        votes.clear()
        compare(rows,stream(p['cues']),'model',votes,2)
        self.assertFalse(votes)

    def test_protection(self):
        for key,value in [('transcript','Imported'),('transcript','Reviewed'),('manualEdits',True)]:
            self.assertEqual(decisions({key:value},{},None,None),[])

    def test_switch_preserves_neighbour_and_invalidates_changed_phone(self):
        p=track()
        p['cues'][0].update(text='Blue sky',words=[dict(text='blue',start=0,end=.8,phones=[{}]),
                                               dict(text='sky',start=.8,end=2,phones=[{}])])
        p['lyricReview']=[dict(index=0,start=0,original='Blue sky',text='Blue light')]
        apply_choices(p,{0})
        self.assertTrue(p['cues'][0]['words'][0]['phones'])
        self.assertNotIn('phones',p['cues'][0]['words'][1])
        self.assertTrue(p['manualEdits'])
        apply_choices(p,{0})
        self.assertEqual(p['cues'][0]['text'],'Blue sky')

    def test_stale_choice(self):
        p=track()
        p['lyricReview']=[dict(index=0,start=0,original='Previous text',text='Alternative')]
        with self.assertRaises(ValueError):apply_choices(p,{0})

    def test_lyric_sheet(self):
        p=track()
        guide(p,'[Verse]\nBlue on the river\nLeft in the snow\nBlue on the river')
        self.assertEqual(p['cues'][1]['text'],'Left in the snow')
        self.assertEqual(p['cues'][1]['start'],3)
        self.assertTrue(p['manualEdits'])
        with self.assertRaises(ValueError):guide(p,'unrelated content belongs elsewhere')

if __name__=='__main__':unittest.main()
