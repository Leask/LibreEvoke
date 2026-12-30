"""Synthetic TRAIN-only tests. No external files or model."""

import unittest

from l3_t2_supply import body, inventory, opposition, read_labels, read_topics, validate


def summarize(questions, labels):
    texts = read_topics(questions)
    return inventory(texts, *read_labels(texts, labels))


class SupervisionTest(unittest.TestCase):
    def test_exact_header_only(self):
        topics = ['qid\ttext\n', '1\tone\n']
        judgments = ['qid\t-\tpid\trel\n', '1\t0\tp\t3\n']
        self.assertEqual(read_topics(body(topics, 'qid\ttext')), {'1': 'one'})
        self.assertEqual(list(body(judgments, 'qid\t-\tpid\trel')), judgments[1:])
        for lines in [[], topics[1:], judgments, ['qid\tname\n']]:
            with self.assertRaises(ValueError):
                body(lines, 'qid\ttext')

    def test_unknown_is_not_grade_zero(self):
        result = summarize(['1\tone', '2\ttwo'], ['1 0 p 3', '1 0 q 1'])
        self.assertEqual(result['missing'], 1)
        self.assertEqual(result['counts']['primary']['normalized'], 0)
        self.assertEqual(result['counts']['topical']['normalized'], 1)
        self.assertFalse(result['eligible_for_document_audit'])

    def test_duplicate_text_cannot_make_synthetic_pair(self):
        r = summarize(['1\tX', '2\t x '], ['1 0 p 3', '2 0 q 0'])
        self.assertEqual(r['normalized'], 1)
        self.assertEqual(r['counts']['primary']['raw_qids'], 0)

    def test_conflicting_grades_remove_entire_text(self):
        r = summarize(['1\tＡ', '2\t a '], ['1 0 p 3', '2 0 p 2', '1 0 q 0'])
        self.assertEqual(r['conflicting_texts'], 1)
        self.assertEqual(r['counts']['primary']['raw_qids'], 1)
        self.assertEqual(r['counts']['primary']['normalized'], 0)

    def test_terms_and_aliases(self):
        self.assertEqual(opposition(dict(enumerate([0, 0, 1, 2, 2, 2, 3, 3]))),
                         dict(primary=10, strong=4, fine=6, topical=5, triple=1))
        result = summarize(['1\tcat', '2\tCat'], ['1 0 x 0', '1 0 y 2', '2 0 a 0', '2 0 b 3'])
        self.assertEqual(result['counts']['primary'],
                         dict(raw_qids=2, eligible_qids=2, pairs=2, normalized=1))
        self.assertEqual(result['counts']['triple']['normalized'], 0)

    def test_unqualified_bridge(self):
        result = summarize(['1\tone', '2\ttwo', '3\tthree', '4\tfour'],
                           ['1 0 x 0', '1 0 y 2', '2 0 y 0', '2 0 z 1', '3 0 z 3',
                            '3 0 w 0', '4 0 w 2', '4 0 m 3'])
        self.assertEqual(result['primary_groups'],
                         dict(n=1, largest=2, inverse=1, with_fine=1, with_triple=0))

    def test_header_counts_and_format(self):
        for row in ['1 0 p 0', '2 0 x 0', '1 0 x 4', '1 0 x', '1 0 x 1.0']:
            with self.assertRaises(ValueError):
                summarize(['1\ta'], ['1 0 p 3', row])
        for row in ['1\tB', '2\t ']:
            with self.assertRaises(ValueError):
                read_topics(['1\tA', row])

    def test_pins(self):
        for oid in ['0' * 64, 'a' * 40]:
            with self.assertRaises(ValueError):
                validate(b'data', 4, oid)
            with self.assertRaises(ValueError):
                validate(b'data', 3, oid)


if __name__ == '__main__':
    unittest.main()
