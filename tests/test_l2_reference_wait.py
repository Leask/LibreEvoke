"""No elapsed-time, lock release or PID exit alone means success."""

import copy
import unittest

from l2_dense_resume import MAPPING, PREFIX, PRIOR_LOCK, PRIOR_LOG, PRIOR_LOGGED_PEAK, PRIOR_SECONDS
from l2_reference_wait import CAPTURE_RUN, LOCK, recovery, state


class Successor(unittest.TestCase):
    def test_recovery(self):
        items = dict.fromkeys(range(1096), 'test')
        items['mapping.npz'] = MAPPING
        old = dict(source='d8801', lock=PRIOR_LOCK, log=PRIOR_LOG, mapping=MAPPING, sha=PREFIX,
                   count=136, reused=68608, encoded=210602, prior_seconds_upper=PRIOR_SECONDS,
                   cumulative_seconds_upper=44500, resumed_peak=19000000000,
                   prior_logged_peak=PRIOR_LOGGED_PEAK)
        times = {'32': 5.97, '256': 39.87, '4096': 658.45, '65536': 8990.75,
                 '69120': 9990, '72704': 10500, '279210': 44400}
        doc = dict(run=CAPTURE_RUN, lock=LOCK, recovery=old, timings=times, files=items,
                   seconds=34601, summary=dict(peak=PRIOR_LOGGED_PEAK))
        recovery(doc)
        for field, value in [('reused', 68609), ('count', 135), ('encoded', 279210),
                             ('sha', 'wrong'), ('lock', LOCK), ('prior_seconds_upper', 0),
                             ('cumulative_seconds_upper', 50000), ('resumed_peak', 0)]:
            bad = copy.deepcopy(doc)
            bad['recovery'][field] = value
            self.assertRaises(RuntimeError, recovery, bad)
        for field, value in [('lock', PRIOR_LOCK), ('run', 'd8801'), ('seconds', 55000)]:
            self.assertRaises(RuntimeError, recovery, {**doc, field: value})
        for key in times:
            self.assertRaises(RuntimeError, recovery, {**doc, 'timings': {**times, key: 0}})

    def test_healthy(self):
        self.assertEqual(state(False, False, True, 287), 'capturing')
        self.assertEqual(state(False, True, True, 8), 'releasing')
        self.assertEqual(state(False, True, False, 70), 'ready')

    def test_inconsistent(self):
        for flags in [(False, False, False, 0), (True, True, False, 0),
                      (False, False, True, 1801), (True, False, True, 0)]:
            with self.assertRaises(RuntimeError):
                state(*flags)
