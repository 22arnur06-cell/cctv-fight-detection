"""Small hand-checkable examples for the reported clip and stream metrics."""

import unittest

import numpy as np

from analysis.cohorts.rwf import roc
from analysis.cohorts.stream import Recording, Rule, alerts, smooth, starts


class ClipTests(unittest.TestCase):
    def test_tied_scores_are_indivisible(self):
        for labels in ([0, 1], [1, 0]):
            auc, recall = roc(np.array(labels), np.array([0.5, 0.5]),
                              np.arange(2), np.ones((1, 2), dtype=int))
            self.assertEqual((auc[0], recall[0]), (0.5, 0.0))

    def test_exact_five_percent_is_allowed(self):
        # The positive ranks just below a single negative.
        for n, expected in ((19, 0.0), (20, 1.0)):
            label = np.array([0, 1] + [0] * (n - 1))
            _, recall = roc(label, -np.arange(n + 1), np.arange(n + 1),
                            np.ones((1, n + 1), dtype=int))
            self.assertEqual(recall[0], expected)


class AlarmTests(unittest.TestCase):
    def test_half_open_event_and_repeated_starts(self):
        self.assertEqual(starts([(1, 3)], [(1, 1.5), (2, 2.5), (3, 4)]), (1, 1))

    def test_one_long_alarm_has_only_one_onset(self):
        self.assertEqual(starts([(1, 2), (3, 4)], [(1, 5)]), (1, 0))
        self.assertEqual(starts([(1, 2), (3, 4)], [(0, 5)]), (0, 1))

    def test_confirmations_release_and_end_of_recording(self):
        r = Recording(slice(0, 6), [1, 2, 3, 4, 5, 6], 7, [], 7)
        values = [0.75, 0.8, 0.5, 0.49, 0.8, 0.9]
        self.assertEqual(alerts(r, values, Rule(0.75, 0.25, 2)), [(2, 4), (6, 7)])

    def test_smoothing_restarts_on_each_recording(self):
        np.testing.assert_allclose(smooth(np.array([1., 0.])), [1., 0.65])
        np.testing.assert_allclose(smooth(np.array([0., 1.])), [0., 0.35])


if __name__ == "__main__":
    unittest.main()
