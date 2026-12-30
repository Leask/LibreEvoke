"""Synthetic L3.6 custody to both 47-column readers. No private corpus."""

from contextlib import ExitStack
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix

import l3_query_corpus as bridge
import l3_query_frozen as frozen
import l3_query_ledgers as ledgers
from l3_lex_cache import key
from l3_lex_score import Lexical
from l3_lex_verify import load
from l3_stream import Semantic
from l3_supply_run import encode, sha
import l3_train_terminal as corpus
import test_l3_accept_process as staged
from test_l3_query_ledgers import BLOCK, bank, bound, fixture


def noop():
    pass


def outer(root, run, *, code=0, pid=None):
    proc = SimpleNamespace(pid=pid or os.getpid(), wait=lambda: code)
    return bridge.observe(root, run, proc)


def change_tf(folder):
    with (folder / 'data.npy').open('r+b') as f:
        f.seek(-4, 2)
        f.write(np.int32(7).tobytes())


def direct(n, order):
    """Construct the reference from the fixture definition, not its artifacts."""
    idx = Semantic([(0, np.arange(n + 1), np.zeros(n, '<u2'),
                     np.full(n, .25, '<f2'))], n, order=order)
    lengths = np.ones(n, '<i4')
    lengths[1] = 0
    post = csc_matrix(lengths[:, None])
    return idx, Lexical(post, lengths, np.asarray([b'a' * 32], dtype='V32'))


class Restore(unittest.TestCase):
    invoke = staged.Process.invoke

    def setUp(self):
        staged.Process.setUp(self)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(bridge, 'PACKAGE', self.pin))
        stack.enter_context(patch.object(frozen, 'LEXICAL', corpus.LEXICAL))
        tx = self.invoke('tx3601', self.pins)
        self.tx_wait = outer(self.root, 'tx3601')
        self.parents = [*self.pins, 'tx3601', *tx, sha(self.blob)]
        for name in ('ta3103', 'tb3101'):
            path = self.root / 'results' / name
            path.rename(path.with_suffix('.unavailable'))
        ty = self.invoke('ty3601', self.parents)
        self.wait = outer(self.root, 'ty3601')
        self.audit = bridge.evidence.verified(self.root, 'ty3601', self.pin, self.parents, *ty)
        self.proof = bridge.Proof('ty3601', tuple(self.parents), *ty, self.tx_wait,
                                  self.wait, sha(encode(self.audit)))
        self.results = self.root / 'results'
        self.folder = self.results / 'tf3001'
        self.full = corpus.terminal(self.root, 'te3301', *self.pins)

    def prepare(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        (self.root / 'cache/t2').rename(self.root / 'cache/offline')
        stack.enter_context(patch('l3_visibility_pilot.tokenizer', side_effect=AssertionError))
        stack.enter_context(patch('l3_wemm_stream.verify_probe'))
        stack.enter_context(patch('l3_lex_score.key',
                                  side_effect=lambda t: b'a' * 32 if t == 'x' else key(t)))
        order = self.audit['order']
        with patch('l3_signed_dry.ORDER', order):
            ref, rows, _, study, headers = fixture(corpus.TOTAL - 1, 1, 4, (2, 2))
        ref.slot[-1] = corpus.BLOCK
        ref.mapping['slot'] = sha(ref.slot)
        # The generic fixture's two alias positions coincide for one alias.
        def distinct(group):
            rows = tuple(((0, corpus.BLOCK, corpus.TOTAL - 2, corpus.TOTAL - 1), g)
                         for _, g in group.rows)
            return group._replace(rows=rows)

        study = type(study)(study.fit_roots, *map(distinct, study[1:]))
        with patch('l3_query_frame.SIZES', dict(depth=2, general=2)):
            roles = tuple(bound(g, h) for g, h in zip(study[1:], headers, strict=True))
        net = bank()
        blocks = [(i, rows[i:i + BLOCK]) for i in range(0, len(rows), BLOCK)]
        teacher = dict(role='document', batch=4, tf32=False, warmup='1' * 64, probe={})
        meta = dict(role='query', prompt='processor(text=text)', markers='2' * 64,
                    upstream_warmup=teacher)
        opt = dict(inputs='a' * 64, seal='b' * 64)
        record = dict(version='L3.4j', order=order, topics=256, positions=1280, slots=1279,
                      encoder=frozen.encoder_key(meta), origin=study.depth.origin,
                      primary=dict(dense_energy=1., bm25_energy=4., beta=.5), **opt)
        raw = encode(record) + b'\n'
        opt.update(parents='c' * 64, encoders=(meta, meta))
        plan = frozen.plan(raw, accepted=sha(raw), order=order, sparse=self.audit,
                           study=study, roles=roles, bank=net, **opt)
        opt.update(calibration=raw, accepted_pin=sha(raw))
        args = (self.root, self.proof, plan.digest(), study, roles, net, ref, blocks, noop)
        return plan, args, opt

    def test_47_column_parity(self):
        plan, args, opt = self.prepare()
        out = bridge.produce(*args, **opt)
        idx, lex = direct(corpus.TOTAL, plan.order)
        expected = ledgers.produce(plan, *args[2:6], idx, lex, *args[6:])
        self.assertEqual(out, expected)
        self.assertEqual([len(out[0][r]) for r in ledgers.ROLES], [47, 47])
        for sparse, signed in ledgers.restore(plan, *args[2:4], *out, noop):
            self.assertEqual(len(signed), 2)
            self.assertEqual(sparse[0][1]['frozen']['semantic_visits'], corpus.TOTAL)
            self.assertEqual(sparse[0][1]['frozen']['lexical_visits'], corpus.TOTAL - 1)
            self.assertEqual(sparse[1][1]['frozen']['lexical_visits'], 0)

    def test_live_mapping_and_snapshot(self):
        mapped, _, _ = load(self.folder, corpus.LEXICAL, source=self.full['corpus'],
                            order=self.full['order'])
        private = bridge._lexical(self.folder, self.full, noop)
        change_tf(self.folder)
        self.assertFalse(mapped.data.flags.writeable)
        self.assertEqual(mapped.data[-1], 7)
        self.assertEqual(private.post.data[-1], 1)
        self.assertEqual(private.post.nnz, mapped.nnz)
        for x in (private.post.data, private.post.indices, private.post.indptr,
                  private.order, private.sorted_keys, private.norm):
            self.assertFalse(x.flags.writeable)
        with self.assertRaisesRegex(ValueError, 'Array identity'):
            bridge._lexical(self.folder, self.full, noop)

    def test_changed_during_consumption(self):
        _, args, opt = self.prepare()

        def blocks():
            yield from args[-2]
            change_tf(self.folder)

        with self.assertRaisesRegex(ValueError, 'Producer changed'):
            bridge.produce(*args[:-2], blocks(), noop, **opt)

    def test_witnesses_and_review(self):
        for name in ('tx_wait', 'ty_wait', 'audit', 'receipt', 'exit_pin'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bridge.accepted(self.root, self.proof._replace(**{name: '0' * 64}))
        with self.assertRaises(FileExistsError):
            outer(self.root, self.proof.run)
        with self.assertRaisesRegex(ValueError, 'Supervisor did not finish'):
            outer(self.root, 'tx3699', code=7)
        data = json.loads((self.root / 'logs/tx3699.wait.json').read_bytes())
        self.assertEqual(data['returncode'], 7)
        drift = self.invoke('ty3602', self.parents)
        bad = bridge.Proof('ty3602', tuple(self.parents), *drift, self.tx_wait,
                           outer(self.root, 'ty3602'), self.proof.audit)
        with self.assertRaisesRegex(ValueError, 'Review drift'):
            bridge.accepted(self.root, bad)
        path = self.root / 'logs/ty3601.wait.json'
        path.rename(path.with_suffix('.old'))
        stale = outer(self.root, 'ty3601', pid=99)
        with self.assertRaisesRegex(ValueError, 'Wait evidence'):
            bridge.accepted(self.root, self.proof._replace(ty_wait=stale))
        (self.results / 'tx3601/prior.npz').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'Projection pin'):
            bridge.accepted(self.root, self.proof)

    def test_same_df_and_malformed_shards(self):
        original = corpus.shard

        def altered(*args):
            side, ptr, keys, half = original(*args)
            if mode == 'weight':
                half[0] = .5
            if mode == 'count':
                side['postings'] += 1
            if mode == 'pointer':
                ptr = ptr[:-1]
            return side, ptr, keys, half

        for mode, reason in [('weight', 'Tile mismatch'), ('count', 'Shard counts'),
                             ('pointer', 'Shard counts')]:
            with patch.object(corpus, 'shard', altered), self.assertRaisesRegex(ValueError, reason):
                bridge._semantic(self.results, self.full, self.audit, noop)
        swapped = dict(self.full, manifests=self.full['manifests'][::-1])
        with self.assertRaisesRegex(ValueError, 'Manifest'):
            bridge._semantic(self.results, swapped, self.audit, noop)
        tail = self.results / 'te3301/rows-0002048.npz'
        tail.write_bytes(tail.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'Block checksum'):
            bridge._semantic(self.results, self.full, self.audit, noop)

    def test_lineage_and_guard(self):
        for field in ('order', 'corpus'):
            with self.assertRaisesRegex(ValueError, 'Lexical lineage'):
                bridge._lexical(self.folder, dict(self.full, **{field: '1' * 64}), noop)
        _, args, opt = self.prepare()
        with self.assertRaisesRegex(ValueError, 'Frozen plan'):
            bridge.produce(*args, **dict(opt, parents='0' * 64))
        for reason in ('Lock lost', 'RSS cap'):
            def guard():
                raise ValueError(reason)

            with self.assertRaisesRegex(ValueError, reason):
                bridge.produce(*args[:-1], guard, **opt)

        def stopped():
            yield from args[-2]
            (self.root / 'logs/tx3601.stop').touch()

        with self.assertRaisesRegex(ValueError, 'Stopped ancestor'):
            bridge.produce(*args[:-2], stopped(), noop, **opt)
