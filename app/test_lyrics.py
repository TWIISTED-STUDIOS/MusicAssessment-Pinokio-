"""V6 untimed reference comparisons, independent of the speech models."""
from copy import deepcopy
import unittest
from consensus import guide
from test_consensus import track

class ReferenceTests(unittest.TestCase):
    def test_compare_before_overwriting_repeated_lyrics(self):
        p=track()
        guide(p,'[Verse]\nBlue on the river\nLeft in the SNOW!\nBlue on the river')
        m=p['lyricMatch']
        self.assertEqual((m['matched'],m['total'],m['detected'],m['percent']),(11,12,12,91.67))
        self.assertEqual(len(m['changes']),1)
        diff=m['changes'][0]
        self.assertEqual((diff['heard'],diff['reference'],diff['start']),('rain','snow',4.5))
        self.assertEqual(m['lines'][1],'Left in the SNOW!')

    def test_omissions_in_either_version(self):
        p=track()
        guide(p,'Blue on the river\nLeft out in the rain\nBlue on river')
        m=p['lyricMatch']
        self.assertEqual([(d['kind'],d['heard'],d['reference']) for d in m['changes']],
                         [('Reference only','','out'),('Transcript only','the','')])
        self.assertLess(m['percent'],100)

    def test_matching_words_and_formatting(self):
        p=track()
        guide(p,'BLUE on the river!\nLeft in the rain\nBlue on the river')
        self.assertEqual(p['lyricMatch']['percent'],100)
        self.assertEqual(p['lyricMatch']['changes'],[])

    def test_retain_uncertain_performer(self):
        p=track()
        p['cues'][1]['voiceMargin']=.02
        guide(p,'Blue on the river\nLeft in the snow\nBlue on the river')
        self.assertEqual(p['cues'][1]['voiceMargin'],.02)

    def test_wrong_sheet_atomic(self):
        p=track()
        old=deepcopy(p)
        for text in ['[Intro]','Here we go --> today','The other unrelated song','a\x00b c d']:
            with self.assertRaises(ValueError):guide(p,text)
            self.assertEqual(p,old)
