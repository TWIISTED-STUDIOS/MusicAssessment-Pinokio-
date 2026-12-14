"""Validate actual lyric coverage, including cues missing from the word list."""
import unittest
from repair import audit
from validation import validate_export

class Coverage(unittest.TestCase):
    def setUp(self):
        self.cue=dict(start=0,end=2,text='Go go home',words=[
            dict(start=0,end=.3,text='go',phones=[dict(start=0,end=.2,phone='G')]),
            dict(start=.4,end=.8,text='go'),
            dict(start=1,end=2,text='home',phones=[dict(start=1,end=2,phone='HH')])])
        self.p=dict(cues=[self.cue],duration=5,tracks={})
    def test_empty_line_still_counts(self):
        self.p['cues'].append(dict(start=2,end=5,text='We are still here'))
        audit(self.p)
        q=self.p['quality']
        self.assertEqual((q['words'],q['timed'],q['covered']),(7,3,2))
        self.assertEqual(q['incomplete'][1]['untimed'],['we','are','still','here'])
    def test_edit_with_stale_records(self):
        self.cue['text']='Go go now'
        audit(self.p)
        self.assertEqual(self.p['quality']['covered'],1)
        self.assertEqual(self.p['quality']['timed'],2)
    def test_overlap(self):
        self.cue['words'][1]['start']=.1
        with self.assertRaisesRegex(ValueError,'overlap'):validate_export(self.p)
    def test_phone_spill(self):
        self.cue['words'][0]['phones'][0]['end']=.32
        with self.assertRaisesRegex(ValueError,'phoneme'):validate_export(self.p)
        audit(self.p)
        self.assertEqual(self.p['quality']['covered'],1)
    def test_missing_phone_time(self):
        del self.cue['words'][0]['phones'][0]['start']
        with self.assertRaisesRegex(ValueError,'phoneme'):validate_export(self.p)
    def test_no_invented_timing(self):
        self.cue.pop('words')
        audit(self.p)
        self.assertEqual(self.p['quality']['timed'],0)
        self.assertEqual(self.p['quality']['words'],3)
        self.assertFalse(self.p['aligned'])
