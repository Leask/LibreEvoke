"""No filename, rank, ID, direction metadata or held-out pair in a public view."""

from collections import Counter
from itertools import product
import unittest

from l3_blind_inputs import View, present


DOCS = (b'a', b'b', b'c', b'd', b'z')
TAPE = tuple(product((False, True), repeat=3))
MASKS = tuple(product((False, True), repeat=2))
SIGNS = tuple(product((-1, 1), repeat=2))


class Presentation(unittest.TestCase):
    def test_independent_positions(self):
        self.assertEqual(View._fields, ('query', 'documents', 'directions'))
        for signs in SIGNS:
            winners = {DOCS[0 if signs[0] == 1 else 1], DOCS[2 if signs[1] == 1 else 3]}
            seen = Counter()
            for tape in TAPE:
                v = present(b'q', DOCS, signs, tape, (True, True))
                self.assertEqual(v.query, b'q')
                self.assertEqual(v.documents[-1], b'z')
                self.assertEqual(set(v.documents), set(DOCS))
                for i, s in enumerate(v.directions):
                    self.assertIn(v.documents[2 * i + int(s < 0)], winners)
                seen[v.directions] += 1
            self.assertEqual(seen, {s: 2 for s in SIGNS})

    def test_permuting_source_does_not_change_the_view(self):
        for tape, mask, (s, t) in product(TAPE, MASKS, SIGNS):
            base = present(b'q', DOCS, (s, t), tape, mask)
            for swap, reverse_a, reverse_b in TAPE:
                a, b = DOCS[:2], DOCS[2:4]
                x, y = s, t
                if reverse_a:
                    a, x = a[::-1], -x
                if reverse_b:
                    b, y = b[::-1], -y
                if swap:
                    a, b, x, y = b, a, y, x
                self.assertEqual(base, present(b'q', (*a, *b, b'z'), (x, y), tape, mask))

    def test_hidden_sign_is_absent_not_just_ignored(self):
        for tape, mask, signs in product(TAPE, MASKS, SIGNS):
            public = present(b'q', DOCS, signs, tape, mask)
            other = list(signs)
            for j, show in enumerate(mask):
                if not show:
                    other[j ^ int(tape[0])] *= -1
                self.assertEqual(public.directions[j] == 0, not show)
            self.assertEqual(public, present(b'q', DOCS, tuple(other), tape, mask))

    def test_exclude_extra_inputs_and_invalid_metadata(self):
        good = [b'q', DOCS, SIGNS[0], TAPE[0], MASKS[0]]
        for pos, bad in [(0, ''), (1, DOCS + (b'x', b'y')), (1, DOCS[:4] + (b'a',)),
                         (1, DOCS[:4] + (15,)), (2, (1, False)), (2, (1, 0)),
                         (3, (True, True)), (4, (1, 1))]:
            args = good.copy()
            args[pos] = bad
            with self.assertRaises(ValueError):
                present(*args)
