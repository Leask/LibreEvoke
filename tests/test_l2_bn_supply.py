"""Synthetic supply gates, no network or corpus."""

import json
import unittest

from l2_bn_supply import audit, parse


class SupplyTest(unittest.TestCase):
    def test_duplicate_or_unresolved(self):
        row = json.dumps(dict(docid='1#0', text='example', title='test')).encode()
        topics = ['1\twhy']
        y = ['1 0 1#0 0']
        self.assertEqual(parse(topics, [row], y)[2]['1']['1#0'], 0)
        for bad in (y + y, ['1 0 1#2 1'], ['2 0 1#0 1'], ['1 0 1#0 2']):
            with self.assertRaisesRegex(ValueError, 'Judgment'):
                parse(topics, [row], bad)

    def test_duplicate_topic_does_not_qualify(self):
        topics = {i: str(i) for i in range(512)}
        labels = {i: {'0#0': 1, '2#0': 0} for i in topics}
        roles = dict(keep=labels, groups=dict(readout=320))
        self.assertTrue(audit(topics, labels, roles)['summary']['ready'])
        topics[511] = '  510  '
        data = audit(topics, labels, roles)
        self.assertFalse(data['summary']['ready'])
        self.assertEqual(data['after']['unique_outside'], 511)

    def test_negative_may_become_outside_after_purge(self):
        labels = {0: {'0#0': 1, '1#0': 1, '1#1': 0}}
        roles = dict(keep={0: ['0#0', '1#1']}, groups=dict(readout=320))
        data = audit({0: 'x'}, labels, roles)
        self.assertEqual(data['before']['outside'], 0)
        self.assertEqual(data['after']['outside'], 1)
