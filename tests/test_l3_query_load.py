"""Forecasts must agree with both independent ledgers and preserve role splits."""

import unittest
from unittest.mock import patch

import numpy as np

import l3_query_ledgers as reader
import l3_query_load as load
import l3_query_load_dry as dry
from l3_stream import Semantic
from l3_supply_run import encode, sha
from test_l3_query_ledgers import bank, bound


def noop():
    pass


def inputs():
    n = 110
    ref, docs, study, lex, headers = dry.signed_fixture(103, 7, (2, 2))
    with patch('l3_query_frame.SIZES', dict(depth=2, general=2)):
        roles = tuple(bound(g, h) for g, h in zip(study[1:], headers, strict=True))
    ptr = np.arange(n + 1)
    idx = Semantic([(0, ptr, ptr[:n] % 5, np.ones(n, '<f2'))], n, order=ref.order)
    df, net = idx.frequencies(), bank()
    plan = reader.Plan('5' * 64, ref.order, sha(df.astype('<i8')), study.digest(),
                       tuple(r.digest() for r in roles), reader.head_pins(net), dry.BETA)
    summary = dict(rows=n, order=ref.order, slots=len(docs), vectors=list(ref.vectors))
    pins = dict(summary=summary, seal=sha(encode(summary)), mapping=dict(ref.mapping))
    args = (plan, plan.digest(), study, roles, net, df, lex, ref, noop)
    return args, pins, idx, docs


class Load(unittest.TestCase):
    def test_whole(self):
        report = load.geometry(dry.N, dry.SLOTS, dry.SIZES)
        self.assertEqual(report['multiplies'], 7306)
        self.assertEqual(report['dots'], 7587376209)
        self.assertEqual(report['logical_operand_bytes'], 37704450048 * 52)
        self.assertEqual(report['signed_merges'], 1852914)
        self.assertEqual(report['sparse_positions'], 7595110971 * 45)
        self.assertEqual(load.geometry(100, 90, (1, 1))['batches'], 2)
        for sizes in ((1,), (0, 3), (1, True)):
            with self.assertRaises(ValueError):
                load.geometry(15, 15, sizes)

    def test_both_readers(self):
        args, pins, idx, docs = inputs()
        report = load.account(*args, **pins)
        columns = reader.produce(*args[:5], idx, *args[6:8], [(0, docs)], noop)
        runs = reader.restore(*args[:3], *columns, noop)
        for name, (left, right) in zip(reader.ROLES, runs, strict=True):
            seen = report['roles'][name]
            semantic = sum(row['frozen']['semantic_visits'] for _, row in left)
            word = sum(row['frozen']['lexical_visits'] for _, row in left)
            signed = sum(row['dense_bm25']['lexical_visits'] for _, row in right)
            self.assertGreater(min(semantic, signed), 0)
            self.assertEqual(seen['traversed'], semantic + word + signed)
            self.assertEqual(seen['semantic_products'], semantic * 43)
            self.assertEqual(seen['lexical_additions'], word * 44 + signed)

    def test_reject_before_use(self):
        args, pins, _, _ = inputs()
        with self.assertRaisesRegex(ValueError, 'Role projection'):
            load.account(*args[:3], args[3][::-1], *args[4:], **pins)
        with self.assertRaisesRegex(ValueError, 'Scoring plan'):
            load.account(args[0], '0' * 64, *args[2:], **pins)
        with self.assertRaisesRegex(ValueError, 'Corpus alignment'):
            load.account(*args[:5], args[5] + 1, *args[6:], **pins)
        for name, value in [('seal', 'a' * 64), ('mapping', {})]:
            with self.assertRaisesRegex(ValueError, 'Reference binding'):
                load.account(*args, **dict(pins, **{name: value}))
        for change in (dict(vectors=('2' * 64,)), dict(order='0' * 64)):
            with self.assertRaisesRegex(ValueError, 'Reference binding'):
                load.account(*args[:7], args[7]._replace(**change), noop, **pins)
        with patch.object(load, 'WIDTH', 512), self.assertRaisesRegex(ValueError, 'Reader width'):
            load.account(*args, **pins)

    def test_geometry_paths(self):
        signed = dry.signed(slots=8328, aliases=9, sizes=(4, 3))
        self.assertEqual(len(signed['times']), 2)
        self.assertEqual(signed['times'][-1]['scored'], 145 * 7)
        n = dry.TILE + 57
        sparse = dry.sparse('medium', n, 1)
        self.assertEqual(sparse['work']['semantic'], n * 6)
        self.assertEqual(len(sparse['checked']), 5)
