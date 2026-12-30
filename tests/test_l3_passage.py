"""Exact passage joins and their impact on TRAIN isolation."""

from itertools import combinations
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

from l3_passage import Apply, decision, exhaustive, join, normalized, rebuild
from l3_supply import Links, grams
from l3_t2_graph import analyze
from l3_t2_text import identifier


class Components(unittest.TestCase):
    def test_launch_namespace_before_any_writes(self):
        from unittest.mock import patch
        import l3_passage_run as runner

        for folder, name, expected in [('z3002', 'z3002', 'CPU'), ('y3002', 'y3002', 'Run location'),
                                       ('z3002', 'z3001', 'Run location'), ('z300', 'z300', 'Run location')]:
            with patch.object(runner, 'CODE', runner.ROOT / 'code' / folder):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0'):
                    with self.assertRaisesRegex(ValueError, '^' + expected + '$'):
                        runner.main(name, 'unused', 'unused')

    def test_same_topic_counts_all_owners(self):
        rows = {1: {'a': 3}, 2: {'b': 1}, 3: {'b': 2, 'a': 3}, 4: {'a': 0, 'b': 2}}
        links = Links(rows)
        apply = Apply(rows, ['a', 'b'], {'a': 1, 'b': 2},
                      {'a': {3, 4}, 'b': {3, 4}}, links)
        apply(1, 0)
        self.assertEqual(apply.joined, 1)
        self.assertEqual(apply.result()['mixed'], dict(topics=2, topic_pairs=2))
        self.assertEqual(apply.topics['fine'], {3})
        self.assertEqual(apply.topics['coarse'], {4})

    def test_replay_keeps_non_target_bridges(self):
        rows = {1: {'a': 3, 'b': 2, 'c': 0}, 2: {'d': 2, 'e': 0}, 3: {'b': 1, 'e': 1}}
        docs = {p: (identifier(p), identifier(p)) for p in 'abcde'}
        queries = {1: 'number one', 2: 'number two', 3: 'bridge'}
        groups = dict(primary={1, 2}, clean_triple={1})
        reference = analyze(rows, docs, queries, {1, 2}, {1}, set())
        links, owners, extra = rebuild(rows, queries, docs, groups, reference)
        self.assertEqual(links.find(1), links.find(2))
        self.assertEqual(owners['b'], 1)
        self.assertEqual(extra['e'], {3})
        reference['stages']['edit']['primary']['groups'] = 2
        with self.assertRaises(ValueError):
            rebuild(rows, queries, docs, groups, reference)

    def test_thresholds_and_missing_edge(self):
        def row(n, s, g):
            return dict(clean_triple=dict(largest=n, squares=s, groups=g))

        old = row(40, 10000, 5100)
        self.assertEqual(decision(old, row(50, 11000, 5000), 1000),
                         dict(supply=True, mass_flag=True, squares_flag=True))
        self.assertEqual(decision(old, row(49, 10999, 4999), 1000),
                         dict(supply=False, mass_flag=False, squares_flag=False))
        with self.assertRaises(ValueError):
            decision(old, row(50, 9999, 5000), 1000)

    def test_strip_clip_then_normalize(self):
        from unittest.mock import MagicMock
        from io import StringIO

        path = MagicMock()
        path.open.return_value = StringIO('pid\ttext\n1\tignored\n2\t   ' + 'A' * 767 + '\u00dfZ\n')
        self.assertEqual(list(normalized(path, ['2'], 'prefix')), ['a' * 767 + 'ss'])
        path.open.return_value = StringIO('1\ta\n')
        with self.assertRaises(ValueError):
            list(normalized(path, ['1', '2'], 'full'))

    def test_exact_boundary(self):
        self.assertEqual(exhaustive(['abcdefghijklmn', 'abcdefghijklm', 'abcdefghijkl', 'xy', 'xy']),
                         {(1, 0)})


@unittest.skipUnless(os.environ.get('L3_PASSAGE_BIN'), 'Requires compiled l3_passage.cpp')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = Path(os.environ['L3_PASSAGE_BIN']).resolve(strict=True)

    def compare(self, texts):
        oracle = set()
        for j, i in combinations(range(len(texts)), 2):
            a, b = grams(texts[i]), grams(texts[j])
            if a and 10 * len(a & b) >= 9 * len(a | b):
                oracle.add((i, j))
        for command in ([self.exe], [self.exe, 'collide']):
            got = []
            stats = join(command, len(texts), texts, lambda i, j: got.append((i, j)), len(texts))
            self.assertCountEqual(got, oracle)
            self.assertEqual(stats['pairs'], len(oracle))

    def test_short_repeated_non_bmp_and_collision(self):
        self.compare(['', 'aaaa', 'aaaa', 'aaaaa', 'aaaaaaa', 'bbbbb', 'abcdef',
                      'abcdefghijklmn', 'abcdefghijklm', 'abcdefghijkl',
                      '\U00020000abcd', '\U00020000abcd', 'abcde' * 10, 'abcde' * 12])

    def test_randomized_against_all_pairs(self):
        rng = random.Random(748)
        texts = []
        for _ in range(24):
            s = ''.join(rng.choice('abc123\u4e2d\u6587') for _ in range(rng.randrange(20, 200)))
            texts.extend([s, s + 'x', s[1:], s[:-4] + 'yy', s[:20] + 'k' + s[21:]])
        rng.shuffle(texts)
        self.compare(texts)

    def test_invalid_input(self):
        for packet in [b'', b'\1\0\0\0\5\0', b'\1\0\0\0\0\0\0\0extra']:
            p = subprocess.run([self.exe], input=packet, capture_output=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse(p.stdout)

    @unittest.skipUnless(sys.platform == 'linux', 'Linux fork accounting')
    def test_fresh_meter_excludes_large_parent(self):
        payload = bytearray(96 * 1024 ** 2)
        stats = join([self.exe], 1, ['abcde'], lambda i, j: self.fail('Unexpected pair'))
        self.assertLess(stats['child_peak_kib'], len(payload) // 1024)
        self.assertGreaterEqual(stats['inherited_peak_kib'], stats['child_peak_kib'])
