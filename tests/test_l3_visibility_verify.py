"""Synthetic corruption probes for the read-only TRAIN receipt audit."""

from array import array
from copy import deepcopy
import unittest
from unittest.mock import patch

from l3_visibility import VIEWS
from l3_visibility_run import groups, report
from l3_visibility_scan import identify, readback
from l3_visibility_verify import audit_contrasts, audit_groups, audit_role, judgments


def fake(tok, texts, role, verify):
    if not verify:
        raise ValueError('No witness')
    return [list(map(ord, t)) for t in texts], [list(map(ord, t[:768])) for t in texts]


class ReceiptTests(unittest.TestCase):
    @patch('l3_visibility_scan.dual', fake)
    def test_nested_classes(self):
        a = 'x' * 509
        texts = [a, a + 'y', 'z' * 770, 'z' * 770, '', '', 'different']

        def stream(wanted):
            return ((i, t) for i, t in enumerate(texts) if wanted is None or i in wanted)

        n = len(texts)
        links, data = identify(None, stream(None), 'document', 0, n)
        data['replay'] = readback(None, stream, 'document', links)
        audit_role(data, n)
        for key, val in (('raw_duplicates', 0), ('truncated', 0), ('raw_tokens', 4)):
            bad = deepcopy(data)
            bad['stats'][VIEWS[0]][key] = val
            self.assertRaises(ValueError, audit_role, bad, n)
        data['replay']['rows'] = 2
        self.assertRaises(ValueError, audit_role, data, n)

    def test_zero_replay(self):
        role = dict(stats={k: dict(records=1, raw_duplicates=0, duplicates=0, raw_tokens=1, truncated=0,
                                  lost_tokens=0, empty_content=0) for k in VIEWS},
                    changed=dict(raw=0, limited=0),
                    replay=dict(rows=0, comparisons={k: [0, 0] for k in VIEWS}))
        audit_role(role, 1)
        role['replay']['rows'] = 1
        self.assertRaises(ValueError, audit_role, role, 1)

    def test_opposite_order_and_old_membership(self):
        a, b = VIEWS
        old = array('I', [0, 1, 2, 0, 1, 2, 6])
        q = {a: ({}, {2: 1}), b: ({}, {})}
        d = {a: ({}, {6: 3}), b: ({}, {6: 5})}
        table, state = groups(old, 3, q, d)

        def stats(link):
            return dict(stats={k: dict(duplicates=len(pair[1])) for k, pair in link.items()})

        data = dict(query=stats(q), document=stats(d), groups=state)
        self.assertEqual(audit_groups(data, old, table, 3), 2)
        bad = table[:]
        bad[4] = 4
        self.assertRaisesRegex(ValueError, 'Prior split', audit_groups, data, old, bad, 3)
        state['reverse']['query_groups'] += 1
        self.assertRaises(ValueError, audit_groups, data, old, table, 3)

    def test_eligibility_is_not_pair_count(self):
        for n in (199, 200, 201):
            rows = {i: {4 * i: 0, 4 * i + 1: 2, 4 * i + 2: 3, 4 * i + 3: 3} for i in range(n)}
            pos = {i: n + i for i in range(4 * n)}
            doc = {VIEWS[0]: ({}, {n + 1: n, n + 2: n}), VIEWS[1]: ({n + 1: n}, {n + 1: n})}
            roots = [0] * (n * 5)
            result = report(rows, pos, doc, roots)
            totals = judgments(rows, roots)
            self.assertEqual(totals['unequal']['pairs'], 5 * n)
            self.assertEqual(totals['fine']['pairs'], 2 * n)
            self.assertEqual(totals['coarse'], dict(pairs=3 * n, queries=n, groups=1, largest=n))
            self.assertIs(result['at_least_half_percent']['coarse'], n <= 200)
            audit_contrasts(result, totals)
            bad = deepcopy(result)
            bad['effects']['coarse']['both']['pairs'] += 1
            self.assertRaises(ValueError, audit_contrasts, bad, totals)
            bad = deepcopy(result)
            bad['relations'][VIEWS[1]]['limited']['fine']['pairs'] -= 1
            self.assertRaises(ValueError, audit_contrasts, bad, totals)
            result['at_least_half_percent']['fine'] = n > 200
            self.assertRaises(ValueError, audit_contrasts, result, totals)

    def test_shared_query_not_double_counted(self):
        rows = {'a': {4: 0, 5: 2, 6: 3}}
        pos = {4: 1, 5: 2, 6: 3}
        doc = {k: ({2: 1}, {2: 1, 3: 1}) for k in VIEWS}
        roots = [0] * 4
        result = report(rows, pos, doc, roots)
        totals = judgments(rows, roots)
        audit_contrasts(result, totals)
        self.assertEqual(result['effects']['coarse']['native_new']['queries'], 1)
        self.assertEqual(result['effects']['coarse']['native_prior']['queries'], 1)
        result['effects']['coarse']['native_prior']['groups'] = 0
        self.assertRaises(ValueError, audit_contrasts, result, totals)
