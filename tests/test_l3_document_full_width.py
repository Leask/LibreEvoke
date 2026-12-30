"""Original Replay and short parameter-free controls for L3.15."""

import unittest

import numpy as np

from l3_document_batch import Block
from l3_document_full_width import ARMS, accounting, authored, collision_width, layout, select
from l3_train_corpus import bind
from l3_train_replay import Replay
from l3_visibility import payload


class TestWidth(unittest.TestCase):
    def test_only_unclipped_unique_view(self):
        doc = dict(stats=dict(student=dict(records=3, raw_duplicates=0, duplicates=1,
                                           truncated=1)),
                   replay=dict(comparisons=dict(student=[0, 1])))
        self.assertEqual(collision_width(doc), dict(width=512, excess=1, positions=3))
        for k, v in [('raw_duplicates', 1), ('duplicates', 2), ('truncated', 0)]:
            changed = dict(doc['stats']['student'], **{k: v})
            with self.assertRaises(ValueError):
                collision_width(dict(doc, stats=dict(student=changed)))

    def test_exact_length_and_truncated_pair(self):
        same = list(range(509))
        self.assertEqual(payload(same, 'document'), payload(same + [8], 'document'))
        self.assertNotEqual(payload(same[:-1], 'document'), payload(same, 'document'))
        self.assertEqual(len(payload(same, 'document')) // 4, 512)

    def test_native_patterns(self):
        rows = authored([list(range(510)), list(range(510, 1020))])
        for name, (order, start) in ARMS.items():
            info = layout(rows, order, start)
            self.assertEqual(info['split'], name in ('middle', 'one_before'))
            if len(order) == 8:
                self.assertEqual(info['live'], 3327)
            with self.assertRaises(ValueError):
                layout(rows, order, start + 1)
        with self.assertRaises(ValueError):
            layout(rows, 'ABCDEFFF', 1536)
        with self.assertRaises(ValueError):
            authored([[1] * 550, [2] * 550])

    def test_project_by_identity_not_slot(self):
        csr = dict(keys=np.array([1, 3, 5], np.uint16),
                   weights=np.array([1., 2., 3.], np.float16),
                   ptr=np.array([0, 2, 3], np.int32))
        original = Block([b'a', b'b'], csr, {})
        picked = select(original, [b'b', b'a'])
        picked.replay(Replay({}))
        self.assertEqual(picked.csr['keys'].tolist(), [5, 1, 3])
        self.assertEqual(picked.csr['weights'].tolist(), [3., 1., 2.])
        self.assertEqual(picked.csr['ptr'].tolist(), [0, 1, 3])
        with self.assertRaises(ValueError):
            select(original, [b'a', b'a'])


def replay(shards):
    cached = (np.array([1], np.uint16).tobytes(), np.array([1], np.float16).tobytes())
    audit = Replay({b'K': cached})
    n = fresh = hits = 0
    unique = set()
    for tokens, values in shards:
        count = len(tokens)
        unique.update(tokens)
        n += count
        new = len(set(tokens) - {b'K'})
        fresh += new
        hits += tokens.count(b'K')
        side = dict(count=count, fresh=new, reused=tokens.count(b'K'),
                    postings=count, tokens=bind(tokens))
        audit.accept(side, tokens, np.arange(count + 1, dtype=np.int32),
                     np.ones(count, np.uint16), np.array(values, np.float16))
    census = dict(records=n, duplicates=n - len(unique),
                  truncated=0, raw_tokens=0, lost_tokens=0)
    return audit.finish(census, dict(restored=1, docs=n, encoded=fresh,
                                     reused=hits, postings=n))


class TestAccounting(unittest.TestCase):
    def test_identical_summary_different_forward_counts(self):
        a, b, hit = b'A', b'B', b'K'
        first = ([a, b, hit], [1, 1, 1])
        second = [a, a, b, hit]
        third = [a, b, b]
        # One changed forward with an alias, versus two without.
        one = replay([first, (second, [2, 2, 1, 1]), (third, [1, 1, 1])])
        two = replay([first, (second, [1, 1, 2, 1]), (third, [2, 1, 1])])
        self.assertEqual(one, two)
        self.assertTrue(one['needs_review'])
        self.assertEqual(accounting(one), dict(extra_prior_hits=1, aliases=2,
                         repeated_forwards=4, changed_positions=2,
                         changed_forward_rows=[1, 2]))

    def test_exact_when_no_alias(self):
        stats = replay([([b'A', b'K'], [1, 1]), ([b'A'], [2])])
        self.assertEqual(accounting(stats)['changed_forward_rows'], [1, 1])
        stats = replay([([b'K', b'K'], [1, 1])])
        self.assertEqual(accounting(stats)['changed_forward_rows'], [0, 0])

    def test_impossible_counts(self):
        stats = replay([([b'A', b'A', b'K'], [1, 1, 1])])
        for name, value in [('fresh', 0), ('restored', 2), ('local_aliases', -1),
                            ('support_drift', 1), ('amplitude_drift', True)]:
            with self.assertRaises(ValueError):
                accounting(dict(stats, **{name: value}))

    def test_alias_is_not_free_to_change(self):
        with self.assertRaisesRegex(ValueError, 'Intra-shard alias'):
            replay([([b'A', b'A', b'K'], [1, 2, 1])])
