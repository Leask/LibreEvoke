"""Check the directed-catalog labels, isolation and single-key routing."""

from dataclasses import replace
import unittest

import numpy as np

import l3_binding as b


def sample(example):
    tags = b.labels(example, [(j, j + 1) for j in range(len(example.text))])
    locations = np.array([np.flatnonzero(tags == j)[0] for j in range(3)])
    keys = np.array([1, 2, 3], dtype=np.int32)
    return b.Code(example, np.eye(128)[tags], tags, locations, keys,
                  np.ones(3, dtype=np.float32))


def roles(row):
    return tuple(row.text[i:j] for i, j in row.spans)


class BindingTests(unittest.TestCase):
    def test_prefix_and_direction(self):
        pattern = []
        for role in ('query', 'document'):
            full = b.samples(role, 12)
            self.assertEqual(b.samples(role, 4), full[:72])
            self.assertEqual(len(full), 792)
            for x, y in zip(full[::2], full[1::2], strict=True):
                self.assertEqual(roles(x), roles(y)[::-1])
                self.assertEqual((x.domain, x.layout), (y.domain, y.layout))
            pattern.append([(r.domain, r.layout, roles(r)) for r in full])
            for domain in b.CATALOGS:
                left, right = [[roles(x) for x in full if x.domain == domain and x.layout == i]
                               for i in range(2)]
                self.assertEqual(left, right)
                self.assertEqual(len(set(left)), 132)
        self.assertEqual(pattern[0], pattern[1])

    def test_tags(self):
        x = b.Example('file', 1, 'to BBB from AA', ((12, 14), (3, 6)))
        y = b.labels(x, [(0, 2), (2, 4), (4, 6), (6, 11), (11, 14)])
        self.assertEqual(y.tolist(), [0, 0, 0, 2, 2, 0, 1, 0])
        for bad in ([(2, 6)], [(2, 6), (7, 14)], [(2, 5), (12, 14)]):
            with self.assertRaises(ValueError):
                b.labels(x, bad)

    def test_held_noninterference(self):
        rows = [sample(x) for x in b.samples('query', 4)]
        held = 'language'
        changed = [replace(r, tags=b.INVERT[r.tags], hidden=-r.hidden)
                   if r.example.domain == held else r for r in rows]
        heads = [b.fit(rows, held, c) for c in (False, True)]
        for i in range(2):
            self.assertTrue(np.array_equal(heads[i], b.fit(changed, held, bool(i))))
        self.assertFalse(np.array_equal(*heads))
        row = rows[0]
        other = replace(row, tags=b.INVERT[row.tags], example=replace(row.example, layout=1))
        for mode in ('original', 'learned', 'swapped', 'inverted'):
            for document in (True, False):
                self.assertTrue(np.array_equal(b.routing(row, mode, heads, document),
                                               b.routing(other, mode, heads, document)))
        np.testing.assert_array_equal(b.predict(row, heads[0]), row.tags)

    def test_position_and_reverse(self):
        row = sample(b.samples('query', 4)[2])
        self.assertEqual(row.example.layout, 1)
        np.testing.assert_array_equal(b.routing(row, 'position', [], False), [3, 8, 10])
        np.testing.assert_array_equal(b.routing(row, 'annotated', [], False), [3, 7, 11])

    def test_live_postings(self):
        rows = [sample(x) for x in b.samples('query', 4)]
        heads = [b.fit(rows, 'language', c) for c in (False, True)]
        data = b.score(rows[:4], rows[:4], heads)
        self.assertEqual(data['bm25']['both'], 0)
        self.assertEqual(data['bm25']['tied'], 4)
        self.assertEqual(data['original']['semantic_visits'], 48)
        self.assertEqual(data['inverted']['semantic_visits'], 16)
        self.assertEqual(data['position']['semantic_visits'], 32)
        self.assertEqual(data['annotated']['scores'], data['learned']['scores'])
        for name in b.ARMS:
            self.assertEqual(data[name]['d_nnz'], 12)
        with self.assertRaises(ValueError):
            b.matrix([replace(rows[0], keys=np.array([1, 1, 3]))], 'original', [], False)

    def test_common_document_bias(self):
        # Both queries prefer the first item despite positive interaction.
        scores = np.array([[4., 1.], [3., 2.]])
        data = b.measure(scores, np.array([1, 4]))
        self.assertEqual((data['interaction'], data['both'], data['top1']), (1, 0, 1))
        self.assertEqual(data['p95_visits'], 4)
        scores = np.array([[2., 1., 3., 0.], [0., 1., 2., 1.],
                           [1., 0., 1., 1.], [0., 1., 1., 1.]])
        data = b.measure(scores, np.arange(4))
        self.assertEqual((data['both'], data['top1'], data['tied']), (1, 0, 2))

    def test_feature_padding_reset(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from l3_binding_run import extract

        class Backend:
            padding = True

            def no_padding(self):
                self.padding = False

            def no_truncation(self):
                pass

            def encode_batch(self, texts, add_special_tokens):
                self_size = max(map(len, texts))
                return [SimpleNamespace(
                    ids=list(range(self_size if self.padding else len(s))),
                    offsets=[(i, i + 1) for i in range(len(s))],
                ) for s in texts]

        tok = SimpleNamespace(backend_tokenizer=Backend())

        def replay(model, tokenizer, role, texts, basis):
            tokenizer.backend_tokenizer.padding = True
            for text in texts:
                state = np.zeros((len(text) + 3, 128))
                out = dict(weights=np.array([1.]), keys=np.array([0]))
                yield out, (None, None, None, None, np.ones(1), state)

        with patch('l3_binding_run.encoded', replay), patch(
                'l3_binding_run.trace', return_value=(None, np.array([0]))):
            rows, _ = extract(None, tok, None, 'document', 4)
            self.assertEqual(len(rows), 72)

    def test_all_controls_and_metrics(self):
        data = np.random.default_rng(1)
        for _ in range(50):
            s = data.integers(0, 4, size=(12, 12)).astype(float)
            reported = b.measure(s, np.ones(12, int))
            order = [s[i, i] > s[i, i ^ 1] for i in range(12)]
            self.assertEqual(reported['both'], sum(
                all(order[i:i + 2]) for i in range(0, 12, 2)))
            self.assertEqual(reported['interaction'], sum(
                s[i, i] + s[i + 1, i + 1] > s[i, i + 1] + s[i + 1, i]
                for i in range(0, 12, 2)))
            self.assertEqual(reported['top1'], sum(
                s[i, i] > np.delete(s[i], i).max() for i in range(12)))

    def test_gate_requires_both_and_retention(self):
        result = {d: {'scores': {key: {a: dict(both=0, top1=40) for a in b.ARMS}
                                  for key in ('00', '01', '10', '11')}}
                  for d in b.CATALOGS}
        for dom in ('file', 'parcel'):
            result[dom]['scores']['01']['learned']['both'] = 14
        self.assertTrue(b.gate(result, 12)['next_check'])
        result['file']['scores']['10']['swapped']['both'] = 1
        self.assertFalse(b.gate(result, 12)['next_check'])
        result['file']['scores']['10']['swapped']['both'] = 0
        result['language']['scores']['11']['original']['top1'] += 11
        self.assertFalse(b.gate(result, 12)['next_check'])


if __name__ == '__main__':
    unittest.main()
