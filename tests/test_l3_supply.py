"""Offline regression checks: identity, isolation and power diagnostics."""

import hashlib
import io
import itertools
import json
import random
import unittest
from unittest.mock import patch

from l3_supply import concentration, grams, identities, isolate, near_edges, norm, parse, scarcity, split
from l3_supply_run import Redirect, verify


def doc(key):
    return json.dumps(dict(docid=key, title='', text='body' + key)).encode()


class InputTest(unittest.TestCase):
    def parse(self, rows=('1 Q0 1#0 1', '1 Q0 2#0 0'), second='2#0'):
        return parse('te', dict(topics=1, judgments=2, passages=2),
                     ['1\t  A  b '], rows, [[doc('1#0')], [doc(second)]])

    def test_two_shards(self):
        qs, ds, ys, stats = self.parse()
        self.assertEqual(qs['te', '1'], 'a b')
        self.assertEqual(set(ds), set(ys['te', '1']))
        self.assertEqual(stats['shards'], [1, 1])

    def test_shard_duplicate_and_missing(self):
        for k in ['1#0', '3#0', 'no-id']:
            with self.assertRaises(ValueError):
                self.parse(second=k)

    def test_unknown_and_duplicate_grade(self):
        for row in ['1 Q0 1#0 0', '1 Q0 2#0 2', '2 Q0 2#0 0']:
            with self.assertRaises(ValueError):
                self.parse(['1 Q0 1#0 1', row])

    def test_resolution_proof(self):
        for name, oid in [('x-train.tsv', hashlib.sha1(b'blob 3\0abc', usedforsecurity=False).hexdigest()),
                          ('docs.gz', hashlib.sha256(b'abc').hexdigest())]:
            item = dict(path=name, bytes=3, oid=oid)
            self.assertEqual(verify(io.BytesIO(b'abc'), item), hashlib.sha256(b'abc').hexdigest())
            for bad in [b'ab', b'abcx', b'bad']:
                with self.assertRaises(ValueError):
                    verify(io.BytesIO(bad), item)

    def test_redirect(self):
        for url in ['http://huggingface.co', 'https://evil-hf.co', 'https://name@cdn.hf.co']:
            with self.assertRaises(ValueError):
                Redirect().redirect_request(None, None, 302, None, {}, url)

    def test_order(self):
        x = {str(i): str(i) for i in range(10)}
        x['a'] = norm('  ０ ')
        s = split(x)
        self.assertEqual(s, split(dict(reversed(list(x.items())))))
        self.assertEqual([len(set(x[q] for q in rows)) for rows in s.values()], [6, 2, 2])
        self.assertTrue(any({'a', '0'} <= set(v) for v in s.values()))


class LinksTest(unittest.TestCase):
    def test_boundary_exhaustive(self):
        rng = random.Random(3001)
        x = 'abcdefghijklmn'
        texts = [x, x[:-1], x[:-2], '', 'aa']
        for n in range(10, 170, 11):
            base = ''.join(rng.choices('xyzab', k=n))
            texts.extend([base, base[:-2], base[1:], base + 'abc'])
        data = dict(enumerate(texts))
        expected = set()
        for i, j in itertools.combinations(data, 2):
            a, b = grams(data[i]), grams(data[j])
            if a and b and 10 * len(a & b) >= 9 * len(a | b):
                expected.add((j, i))
        self.assertIn((1, 0), expected)
        self.assertNotIn((2, 0), expected)
        self.assertEqual(set(near_edges(data)), expected)
        with patch('l3_supply.zlib.crc32', return_value=42):
            self.assertEqual(set(near_edges(data)), expected)

    def test_transitive_teacher_clone_and_page_namespace(self):
        a, b, c, other = ('th', '1#0'), ('th', '2#0'), ('th', '2#1'), ('te', '1#0')
        docs = {a: ('a', 'abc', 'same'), b: ('b', 'def', 'same'),
                c: ('b', 'ghi', 'c'), other: ('', 'xyz', 'd')}
        _, roots, _ = identities({}, docs)
        self.assertEqual(roots[a], roots[c])
        self.assertNotEqual(roots[a], roots[other])

    def test_common_prefix_and_unicode(self):
        repeated = 'กขคงจฉชซฌญ' * 4
        strings = {i: repeated + str(i) for i in range(40)}
        strings[40] = 'తెలుగు' * 7
        strings[41] = 'తెలుగు' * 9
        expected = set()
        for i, j in itertools.combinations(strings, 2):
            a, b = grams(strings[i]), grams(strings[j])
            if len(a & b) / len(a | b) >= 0.9:
                expected.add((j, i))
        self.assertIn((41, 40), expected)
        self.assertEqual(set(near_edges(strings)), expected)

    def test_conflict_and_transitive_purge(self):
        a, b, c = [('th', n) for n in 'abc']
        x, y, z, w, k = [('th', n) for n in ('1#0', '1#1', '2#0', '3#0', '4#0')]
        qs = {a: 'new', b: 'old', c: 'other'}
        docs = {p: ('', p[1], p[1]) for p in [x, y, z, w, k]}
        docs[w] = ('', w[1], z[1])
        labels = {a: {x: 1, y: 0, z: 1, k: 0}, b: {w: 1}}
        roles = {'th': dict(fit=[a], readout=[b], unused=[c])}
        data, keep, _ = isolate(qs, docs, labels, roles)
        self.assertEqual(keep[a], [k])
        self.assertEqual(data['th']['conflicts'], 1)
        self.assertEqual(data['th']['mixed_aliases']['same_page'], 1)
        self.assertEqual(data['th']['mixed_aliases']['teacher_text'], 0)
        self.assertEqual(data['th']['missing'], 1)
        self.assertFalse(data['th']['supply_eligible'])

    def test_duplicate_opposite_evidence_across_languages(self):
        a, b = ('th', '1'), ('te', '1')
        x, y = ('th', '5#2'), ('te', '7#0')
        docs = {x: ('', 'text', 'text'), y: ('', 'text', 'text')}
        roles = {q[0]: dict(fit=[q], readout=[], unused=[]) for q in [a, b]}
        result, keep, _ = isolate({a: 'abc', b: 'abc'}, docs, {a: {x: 1}, b: {y: 0}}, roles)
        self.assertEqual(keep, {a: [], b: []})
        self.assertEqual(result['te']['mixed_aliases']['teacher_text'], 1)
        self.assertEqual(result['th']['mixed_aliases']['same_page'], 0)

    def test_removed_positive(self):
        x, y, z = [('th', n) for n in ('1#0', '1#1', '2#0')]
        counts = scarcity({0: [y, z]}, {0: 'new'}, {0: {x: 1, y: 0, z: 1}})
        self.assertEqual((counts['outside'], counts['original_outside']), (1, 0))

    def test_shared_rival(self):
        rows = {i: {i: 1, 10: 0} for i in range(10)}
        ids = {i: i for i in range(11)}
        self.assertEqual(concentration(rows, rows, ids, ids)['inverse'], 1)
        self.assertEqual(concentration(rows, rows, ids, ids, True)['inverse'], 10)


if __name__ == '__main__':
    unittest.main()
