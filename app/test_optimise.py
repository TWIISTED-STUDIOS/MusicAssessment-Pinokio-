import unittest
from unittest.mock import Mock
from copy import deepcopy

from recovery import recover
from optimise import protected, safe


class OptimisationTests(unittest.TestCase):
    def setUp(self):
        self.n = dict(ctc=[.5, .8], vocal=None, qwen=None)
        word = dict(text='day', start=.5, end=.8)
        self.rows = [dict(word, cue=1, index=0, neural=self.n)]
        self.p = dict(duration=2, cues=[dict(word, words=[word])], sync=dict(words=self.rows))
        self.model = Mock()
        self.model.fit.return_value = [[.25, .55]]

    def retry(self):
        return recover(self.p, bytes(32000), self.model, Mock())

    def test_retry_only_missing(self):
        original = deepcopy(self.p['cues'])
        self.assertEqual(self.retry(), 1)
        self.assertEqual(self.n['qwen'], [.5, .8])
        self.assertTrue(self.n['recovered'])
        self.assertEqual(self.retry(), 0)
        self.model.fit.assert_called_once()
        self.assertEqual(original, self.p['cues'])

    def test_needs_independent_support(self):
        self.n['ctc'] = [.5, .95]
        self.assertEqual(self.retry(), 0)
        self.assertIsNone(self.n['qwen'])

    def test_reject_overlap_with_existing_estimate(self):
        self.p['cues'].append(dict(text='night', start=1.3, end=1.7))
        self.rows.append(dict(cue=2, index=0, neural=dict(qwen=[.77, 1.7])))
        self.assertEqual(self.retry(), 0)
        self.assertIsNone(self.n['qwen'])

    def test_protected_lines(self):
        for key in ('reviewed', 'edited', 'precisionEdited', 'timingEdited'):
            self.assertTrue(protected({key: True}))
        self.assertFalse(protected({'precisionEdited': False}))

    def test_cannot_trade_neural_support_for_fewer_flags(self):
        before = dict(flags=['End early'], refits=2, review=True, neural=dict(status='Supported'))
        after = dict(before, flags=[], review=False, neural=dict(status='Check timing'))
        self.assertFalse(safe(before, after))
        self.assertTrue(safe(before, dict(before, flags=[], review=False)))
