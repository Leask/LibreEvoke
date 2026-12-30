"""Role separation and single-arm training inputs on synthetic text only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from l3_disclosure import compile_arm
from l3_supply_run import encode
from l3_train_draw import Split, draw, signs, split
from l3_train_pack import MASKS, materialize
from l3_train_reader import pinned, read, serialize
from test_l3_disclosure import batch


class Draw(TestCase):
    def test_whole_roots_reserved_even_when_not_sampled(self):
        roots = (0, 1, 2, 3, 4, 4, 4, 4)
        a = split([0, 1, 2, 3], roots, 2, 2)
        self.assertEqual(a, split([3, 2, 0, 1], roots, 2, 2))
        self.assertEqual(set(a.reserved), {4, *a.depth})
        self.assertEqual(len(set(a.fit + a.depth + a.general)), 6)
        self.assertEqual({roots[i] for i in a.general}, {4})
        with self.assertRaises(ValueError):
            split([0, 4, 2], roots, 1, 1)
        with self.assertRaises(ValueError):
            split([0, 0, 1], roots, 1, 2)
        with self.assertRaises(ValueError):
            split([0, 1, 2], roots, 2, 6)

    def test_order_and_independent_pairing(self):
        row = list(enumerate((3, 2, 3, 2, 3, 2, 0, 3, 1)))
        orders = set()
        for i in range(64):
            plan = draw(i, 'q', row, {7: 0})
            self.assertEqual(plan, draw(i, 'q', row[::-1], {7: 0}))
            keys = [0 if p == 7 else p for p in plan.shown + plan.diagnostic]
            self.assertEqual(set(keys), set(range(7)))
            self.assertEqual([row[k][1] for k in keys], [3, 2, 3, 2, 0, 3, 2])
            orders.add(tuple(sorted(zip([keys[0], keys[2], keys[5]],
                                        [keys[1], keys[3], keys[6]]))))
        self.assertEqual(len(orders), 6)
        self.assertIsNone(draw(0, 'q', row, {7: 0, 8: 0}))
        self.assertIsNone(draw(0, 'q', row, {6: 1}))
        with self.assertRaises(ValueError):
            draw(0, 'q', row + [row[0]], {})

    def test_mask_does_not_depend_on_hidden_signs(self):
        for i in range(64):
            a, b = signs((1, 1), i), signs((1, -1), i)
            self.assertEqual(set(a), set(MASKS))
            for key in ('first', 'blind', 'noise'):
                self.assertEqual(a[key], b[key])
            self.assertNotEqual(a['second'], b['second'])
            self.assertEqual(a['noise'], signs((-1, -1), i)['noise'])


class Export(TestCase):
    def setUp(self):
        x = batch()
        a = compile_arm(**dict(x, reveal=(True, True), scale=1.))
        b = compile_arm(**dict(x, reveal=(False, False), scale=1.))
        self.args = [Split((0, 1), (), (), ()), x['plans'], a, b,
                     x['tokens'], x['questions'], x['index']]

    def test_roundtrip(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            files, _ = materialize(d, *self.args)
            raw = pinned(d / 'inputs.json', files['inputs.json'])
            for arm in MASKS:
                name = arm + '.json'
                lab = pinned(d / name, files[name])
                sample = read(raw, lab, MASKS[arm], 2)
                for i, (v, offset) in enumerate(sample):
                    ref = self.args[2][1 - i]
                    self.assertEqual(v[:2], ref.view[:2])
                    self.assertEqual(offset, ref.offsets)
                    self.assertEqual(v.directions, signs(ref.view.directions, i)[arm])
                    self.assertEqual(json.loads(raw)[i], serialize(v, offset))
            with self.assertRaises(ValueError):
                pinned(d / 'both.json', files['first.json'])
            with self.assertRaises(FileExistsError):
                materialize(d, *self.args)

    def test_reject_label_and_input_drift(self):
        e = self.args[2][0]
        row = serialize(*e)
        for bad in ([[1, 1]], [[True, 0]], [[1, 0, 0]], [], [[0, 0]]):
            with self.assertRaises(ValueError):
                read(encode([row]), encode(bad), (1, 0), 1)
        row[0][1] = row[0][2]
        with self.assertRaises(ValueError):
            read(encode([row]), encode([[1, 0]]), (1, 0), 1)

    def test_reject_both_arms_with_same_wrong_scores(self):
        for j in (2, 3):
            self.args[j] = tuple(x._replace(offsets=(1.,) * 5) for x in self.args[j])
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'Full BM25'):
            materialize(Path(tmp).resolve(), *self.args)

    def test_reject_wrong_winner(self):
        a, b = self.args[2]
        s, t = a.view.directions
        self.args[2] = (a._replace(view=a.view._replace(directions=(-s, t))), b)
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'Direction'):
            materialize(Path(tmp).resolve(), *self.args)
