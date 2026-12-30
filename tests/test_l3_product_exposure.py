import unittest
from unittest.mock import Mock

import numpy as np

from l3_product_exposure import Veto, assemble, bank_rows, pinned


class ExposureTest(unittest.TestCase):
    def setUp(self):
        self.us = [[1, 'a' * 64, 9, [['A', 1]]]]
        self.slates = {
            'es': dict(rows=[[2, 8, [['B', 2]]]], excluded=[5, 6], reserved=[4, 5]),
            'jp': dict(rows=[], excluded=[], reserved=[]),
        }
        self.graphs = {
            'es': dict(rows=[[5, 6, ['E', 'F']]], family={'E': 4, 'F': 4}),
            'jp': dict(rows=[], family={}),
        }

    def run_inventory(self):
        return assemble(self.us, self.slates, self.graphs,
                        [(3, 'C', 3)], [(3, 'D', 6), (4, 'G', 6)])

    def test_union(self):
        veto, result = self.run_inventory()
        self.assertEqual(result['shortcut']['queries'], 3)
        self.assertEqual(result['with_graph']['products'], 5)
        self.assertEqual(result['all'], dict(queries=6, products=7, linked_families=5,
                                             reserved_only=1, veto_families=6, query_keys=1))
        self.assertEqual(veto.conflicts(5, 'a' * 64, 'D', 5), {'query', 'query_key', 'item', 'proxy'})
        self.assertEqual(veto.conflicts(product='Z', root=6), {'proxy'})
        self.assertEqual(veto.conflicts(product='Z'), set())
        self.assertNotIn('a' * 64, repr(veto))

    def test_equal_ids_across_markets_not_additive(self):
        self.slates['jp']['rows'].append([7, 2, [['A', 7]]])
        _, result = self.run_inventory()
        self.assertEqual(result['all']['products'], 7)
        self.assertEqual(result['all']['linked_families'], 6)

    def test_no_proxy_from_missing_id(self):
        for unknown in (None, False, -1, 1814924):
            with self.assertRaisesRegex(ValueError, 'Invalid root'):
                Veto().add([1], [('p', unknown)])

    def test_drift(self):
        for key, broken in [('excluded', [5]), ('reserved', [5]), ('reserved', [1, 4])]:
            before = self.slates['es'][key]
            self.slates['es'][key] = broken
            with self.assertRaises(ValueError):
                self.run_inventory()
            self.slates['es'][key] = before

    def test_both_banks_include_discarded_and_unmatched_rows(self):
        bank = [(i, [str(i * 8 + j) for j in range(8)]) for i in range(1024)]
        keep = np.tile(np.arange(8120), (2, 1))
        data = dict(family=np.arange(16384).reshape(2, -1),
                    flags=np.zeros((2, 8192), dtype=int), keep=keep)
        data['flags'][0, 8120:] = 1
        a, b = bank_rows([bank, bank], data)
        self.assertEqual((len(a), len(b)), (16240, 144))
        self.assertEqual([b[0][2], b[72][2]], [8120, 16312])
        keep[0, 3] = 999
        with self.assertRaisesRegex(ValueError, 'alignment'):
            bank_rows([bank, bank], data)

    def test_refuse_redirects_and_wrong_digest(self):
        path = Mock()
        with self.assertRaisesRegex(ValueError, 'identity path'):
            pinned(path, '0' * 64)
        path.read_bytes.assert_not_called()
        path.resolve.return_value = path
        path.read_bytes.return_value = b'bad'
        with self.assertRaisesRegex(ValueError, 'digest'):
            pinned(path, '0' * 64)
