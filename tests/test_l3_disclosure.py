"""Closed seven-endpoint TRAIN preparation, synthetic batches only."""

from itertools import permutations, product
from unittest import TestCase, mock

from l3_blind_inputs import View
from l3_disclosure import Example, Plan, Question, compile_arm
from l3_visibility import payload
from test_l3_lex_score import fixture


TOPICS = ('b', 'a')
DOCS = ['a a', 'b b', 'a c', 'c', 'a b', 'a', 'b', 'b b b', 'c', 'a'] * 2
TAPE = tuple(product((False, True), repeat=3))
MASKS = tuple(product((False, True), repeat=2))


def batch():
    # 7 is a judged student alias of 2 with different BM25. Background
    # 8 looks identical to 5, and is text-linked to background 9.
    tokens, questions, table, plans = {}, {}, {}, []
    for j, topic in enumerate(TOPICS):
        start = j * 10
        questions[topic] = Question(payload([21 - j], 'query'), (topic,))
        table[topic] = {str(start + i): g for i, g in enumerate((3, 2, 3, 2, 0, 3, 2, 3))}
        for i in range(start, start + 10):
            tokens[i] = payload([100 + i], 'document')
        tokens[start + 7] = tokens[start + 2]
        tokens[start + 8] = tokens[start + 5]
        plans.append(Plan(topic, tuple(range(start, start + 5)),
                          (start + 5, start + 6), TAPE[0]))
    return dict(plans=tuple(plans), reveal=MASKS[1], table=table,
                positions={str(i): i for i in range(20)}, roots=[0, 1] + [0] * 10 + [1] * 10,
                edges={(9, 8), (19, 18)}, tokens=tokens, questions=questions,
                index=fixture(DOCS), scale=.7)


class Disclosure(TestCase):
    def test_only_public_fields_in_display_order(self):
        x = batch()
        self.assertEqual(Example._fields, ('view', 'offsets'))
        for tape in TAPE:
            x['plans'] = tuple(p._replace(flips=tape) for p in x['plans'])
            result = compile_arm(**x)
            self.assertEqual(len(result), 2)
            for i, item in enumerate(result):
                self.assertIs(type(item), Example)
                self.assertIs(type(item.view), View)
                topic = TOPICS[1 - i]
                self.assertEqual(item.view.query, x['questions'][topic].student)
                allowed = {x['tokens'][j]: j for j in x['plans'][1 - i].shown}
                self.assertEqual(set(item.view.documents), set(allowed))
                all_scores = x['index'].score([topic], .7).scores
                self.assertEqual(item.offsets, tuple(all_scores[allowed[d]]
                                                     for d in item.view.documents))
                self.assertTrue(all(type(a) is float for a in item.offsets))

    def test_hidden_changes_invariant_across_whole_batch(self):
        # All four latent training signs for b, both diagnostic signs,
        # all permutations and masks. Only visible signs may differ.
        x = batch()
        for tape, reveal in product(TAPE, MASKS):
            p, other = x['plans']
            x.update(plans=(p._replace(flips=tape), other), reveal=reveal)
            seen = set()
            for a, b, c in product((2, 3), repeat=3):
                x['table']['b'].update({'0': a, '1': 5 - a, '2': b, '3': 5 - b,
                                        '7': b, '5': c, '6': 5 - c})
                result = compile_arm(**x)
                seen.add(result)
                view = result[1].view
                grades = {x['tokens'][k]: x['table']['b'][str(k)] for k in p.shown}
                for j, show in enumerate(reveal):
                    left, right = view.documents[2 * j:2 * j + 2]
                    truth = grades[left] - grades[right]
                    self.assertEqual(view.directions[j], truth if show else 0)
            self.assertEqual(len(seen), 2 ** sum(reveal))
            self.assertEqual(len({r[0] for r in seen}), 1)
            self.assertEqual(len({(r[1].view.documents, r[1].offsets) for r in seen}), 1)
            for result in seen:
                self.assertEqual(tuple(map(bool, result[1].view.directions)), reveal)

    def test_no_order_or_diagnostic_tail(self):
        x = batch()
        expected = compile_arm(**x)
        p, other = x['plans']
        x['plans'] = (other, p._replace(shown=(3, 2, 1, 0, 4), diagnostic=(6, 5)))
        x['table']['b'] = dict(reversed(x['table']['b'].items()))
        self.assertEqual(compile_arm(**x), expected)

    def test_held_alias_through_two_background_documents(self):
        x = batch()
        x['edges'].add((9, 0))
        # Seven different ordinals and student inputs, both ends grade 3.
        self.assertEqual(len({x['tokens'][i] for i in range(7)}), 7)
        with self.assertRaisesRegex(ValueError, 'Repeated or mixed'):
            compile_arm(**x)

    def test_unjudged_sibling_is_not_a_positive(self):
        x = batch()
        x['plans'] = (x['plans'][0]._replace(diagnostic=(8, 6)), x['plans'][1])
        with self.assertRaisesRegex(ValueError, 'Explicit judgment'):
            compile_arm(**x)

    def test_abort_whole_arm_before_first_lookup(self):
        x = batch()
        x['table']['a']['17'] = 1
        with mock.patch.object(x['index'], 'offsets') as score:
            with self.assertRaisesRegex(ValueError, 'Repeated or mixed'):
                compile_arm(**x)
            score.assert_not_called()

    def test_root_coverage_and_identity(self):
        for case in ('omit', 'edge', 'tokens', 'pid', 'topic', 'role', 'query', 'extra'):
            x = batch()
            if case == 'omit':
                del x['tokens'][9]
            elif case == 'edge':
                x['edges'].add((19, 0))
            elif case == 'tokens':
                x['tokens'][19] = x['tokens'][9]
            elif case == 'pid':
                x['positions'].update({'1': 0, '0': 1})
            elif case == 'topic':
                x['roots'] = [0] * 22
            elif case == 'role':
                x['tokens'][0] = payload([321], 'query')
            elif case == 'query':
                x['questions']['a'] = x['questions']['b']
            elif case == 'extra':
                x['tokens'][20] = payload([32], 'document')
            with self.subTest(case=case), self.assertRaises(ValueError):
                compile_arm(**x)

    def test_nonselected_root_is_not_exposed(self):
        x = batch()
        expected = compile_arm(**x)[1]
        x['plans'] = x['plans'][:1]
        del x['questions']['a']
        x['tokens'] = {k: v for k, v in x['tokens'].items() if k < 10}
        self.assertEqual(compile_arm(**x), (expected,))
        x['table']['a']['5'] = 3
        with self.assertRaisesRegex(ValueError, 'Judgment binding'):
            compile_arm(**x)

    def test_reject_bad_assignments(self):
        for args in (dict(shown=(0, 2, 1, 3, 4)), dict(shown=(False, 1, 2, 3, 4)),
                     dict(diagnostic=(0, 6)), dict(diagnostic=(4, 6)),
                     dict(shown=(0, 1, 2, 3, 7)), dict(flips=(1, True, True))):
            x = batch()
            x['plans'] = (x['plans'][0]._replace(**args), x['plans'][1])
            with self.subTest(args=args), self.assertRaises(ValueError):
                compile_arm(**x)

    def test_binding_depends_on_original_pid_not_just_student_bytes(self):
        x = batch()
        original = compile_arm(**x)
        p, other = x['plans']
        x['plans'] = (p._replace(shown=(0, 1, 7, 3, 4)), other)
        different = compile_arm(**x)
        self.assertEqual(original[1].view, different[1].view)
        self.assertNotEqual(original[1].offsets, different[1].offsets)
        # Swapping the source rows before building a same-size index
        # cannot be detected here. The authenticated TF loader is mandatory.
        x['plans'] = (p, other)
        rows = DOCS.copy()
        rows[2], rows[7] = rows[7], rows[2]
        x['index'] = fixture(rows)
        self.assertEqual(compile_arm(**x), different)


class Matching(TestCase):
    def test_rank_matching_discloses_a_hidden_direction(self):
        # a < b < c < d by lexical score. Given unordered pairs ac, bd
        # and a over c, which hidden orientations can produce these pairs?
        def compatible(high, low, sorted_only):
            found = 0
            for h, l in product(permutations(high), permutations(low)):
                if sorted_only and (h != tuple(sorted(h)) or l != tuple(sorted(l))):
                    continue
                pairs = {''.join(sorted(p)) for p in zip(h, l, strict=True)}
                found += pairs == {'ac', 'bd'}
            return found

        for ordered, expected in ((True, (1, 0)), (False, (2, 2))):
            counts = tuple(compatible(h, l, ordered) for h, l in [('ab', 'cd'), ('ad', 'bc')])
            self.assertEqual(counts, expected)

    def test_third_pair_reserved_without_disclosing_its_orientation(self):
        # A spare family per grade, two displayed pairs, one reserved.
        # Count *ordered* choices before presentation, not just matches.
        for signs in product((0, 1), repeat=3):
            pairs = ('ac', 'bd', 'ef')
            high = [pair[s] for s, pair in zip(signs, pairs, strict=True)] + ['g']
            low = [pair[1 - s] for s, pair in zip(signs, pairs, strict=True)] + ['h']
            matched = 0
            for h, l in product(permutations(high, 3), permutations(low, 3)):
                first, second, reserve = (''.join(sorted(p)) for p in zip(h, l, strict=True))
                matched += {first, second} == {'ac', 'bd'} and reserve == 'ef'
            self.assertEqual(matched, 2)
