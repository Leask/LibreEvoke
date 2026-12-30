"""The capacity screen counts padding, not latency or retrieval quality."""

import unittest
from unittest.mock import patch

import l3_teacher_capacity as ec


class TeacherCapacityTest(unittest.TestCase):
    def test_windows(self):
        for n in (ec.M, ec.Q, 8192, 8703):
            starts = ec.starts(n)
            self.assertEqual(len(set(starts)), 16)
            self.assertTrue(all(i % 512 == 0 and i + 512 <= n for i in starts))
        with self.assertRaises(ValueError):
            ec.starts(8191)

    def test_ties_and_tail(self):
        c = ec.costs([2] * 8, [1, 1, 1, 8, 1, 8, 8, 8])
        self.assertEqual(c['positions'], 36)
        self.assertEqual(c['padded']['tokens']['squared'], 260)
        self.assertEqual(c['padded']['chars']['positions'], 64)
        self.assertEqual(c['lengths'], {'50': 1, '90': 8, '95': 8, '100': 8})
        with self.assertRaises(ValueError):
            ec.costs([1, 2], [10, 20])

    def test_no_mixing(self):
        c = ec.costs([1] * 1024, ([1] * 510 + [20, 20]) + ([20, 20] + [1] * 510))
        self.assertEqual(c['padded']['tokens']['shards'], [588] * 2)
        self.assertEqual(c['padded']['tokens']['squared'], 1016 + 8 * 400)

    def test_role_offsets(self):
        corpus = ['a', 'a ', 'a ', '<image>', 'x' * 768 + '<video>'] + ['b'] * 8187
        roots = [0, 1, 2, 2, 4, 5] + [6] * 8187
        stats, sample = ec.collect(enumerate(corpus, 1), roots, 1, 8192, ec.MEDIA)
        self.assertEqual(stats['prefix'], dict(unique=5, split_keys=0))
        self.assertEqual(stats['stripped'], dict(unique=4, split_keys=1))
        self.assertEqual(stats['trimmed'], 2)
        self.assertEqual(stats['unsafe'], 1)
        self.assertEqual(stats['skipped'], 1)
        self.assertIsNone(sample[3])
        self.assertEqual(sample[4], 'x' * 768)
        with self.assertRaises(ValueError):
            ec.collect(enumerate(corpus, 0), roots, 1, 8192, ec.MEDIA)

    @patch.object(ec, 'budget')
    def test_never_substitute(self, _):
        class Tokenizer:
            @staticmethod
            def token_to_id(_token):
                return 5

        stages = ec.probe([None] * 8192, self.fail, Tokenizer())
        self.assertEqual(stages['8192'], dict(checked=0, mismatches=0, work=None))
        self.assertEqual(ec.render(' a \n b  '), '\n<|im_start|>user\na \n b<|im_end|>\n<embedding>')


if __name__ == '__main__':
    unittest.main()
