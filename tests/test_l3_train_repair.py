"""Synthetic T2 isolation, decision inequalities and independent LP checks."""

from copy import deepcopy
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np

import l3_query_grading as grading
import l3_train_context as context
from l3_train_dominance import replay
import l3_train_repair as repair
import test_l3_signed_binding as binding
from l3_supply_run import encode, sha
from l3_train_exposure import guard, margins
from test_l3_train_exposure import repair_case


def two(temperature=.1):
    b = repair_case()
    return repair.problem(b.weights, b.hits, b.lexical, b.signs, 1., temperature)


class Certificates(unittest.TestCase):
    def test_rank_only_and_tv_only(self):
        x = two()
        fast = repair.diagnose(x)
        slow = repair.diagnose(two(1.))
        self.assertGreater(fast['price'], 1.)
        self.assertLess(slow['price'], 1.)
        self.assertFalse(fast['context']['mutable'])
        for e in fast['errors']:
            self.assertEqual(e['mass']['status'], 'gain')
            self.assertTrue(e['rank_specific'] and e['flat_specific'])
            self.assertFalse(e['anchored_active'])
            # This screen uses just one swap, not both disjoint swaps.
            discount = (1. + 1. / np.log2(3.)) / 2.
            floor = discount * (2. + 2. * repair.TARGET) - x.initial
            self.assertAlmostEqual(e['rank']['lower'], floor)
        counts = repair.summarize([fast, slow])
        self.assertEqual(counts['mass_specific'], 4)
        self.assertEqual(counts['rank_all'], 1)
        self.assertEqual(counts['mass_all'], 1)
        self.assertEqual(counts['errors'], 8)

    def test_exposure_and_mass_intersections(self):
        # Preserve the channel distinction even if the optimum is unresolved.
        b = repair_case()
        lex = b.lexical.copy()
        lex[0] = .01
        data = repair.problem(b.weights, b.hits, lex, b.signs, 1., .1)
        summary = repair.summarize([repair.diagnose(data)])
        self.assertEqual(summary['dominated'], 2)
        self.assertEqual(summary['split'], 2)
        self.assertEqual(summary['dominated_mass_gain'], 2)
        self.assertEqual(summary['split_mass_gain'], 2)

    def test_published_opportunity(self):
        table = replay()
        self.assertEqual(table['bounds']['dominated'], 225)
        self.assertEqual(table['bounds']['intersection_at_least'],
                         dict(free=223, free_not_box=128, free_not_spectral=176))
        self.assertEqual(table['bounds']['topics_at_least']['free_not_spectral'], 44)

    def test_no_tie_is_not_short_margin(self):
        w = np.array([.4, .6])
        signs = np.array([1, -1])
        a = np.zeros((5, 2))
        a[0, 0] = 1.
        for top, tag in [(-.1, 'no_tie'), (0., 'boundary'), (.00005, 'short_margin')]:
            offset = np.array([0., .99994 - top, 0., 0., 0.])
            x = repair.problem(w, a, offset, signs, 1., 1.)
            self.assertEqual(repair.assess(x, (0, 1))['geometry'], tag)
        with self.assertRaises(ValueError):
            repair.assess(two(), (1, 0))

    def test_dual_bound_against_direct_enumeration(self):
        rng = np.random.default_rng(3100)
        for _ in range(8):
            p = rng.dirichlet(np.ones(4))
            c = rng.normal(size=4)
            # Every vertex for this piecewise linear price can be
            # represented by fully draining a donor subset to one key.
            for tv in (0., 1.):
                exact = 0.
                for donors in range(16):
                    for sink in range(4):
                        q = p.copy()
                        q[[bool(donors & 1 << i) for i in range(4)]] *= repair.FLOOR
                        q[sink] += 1. - q.sum()
                        cost = (q - p) @ c + tv * np.abs(q - p).sum() / 2.
                        exact = min(exact, cost)
                self.assertAlmostEqual(repair.lower_price(p, c, tv), exact)

    def test_reference_replay(self):
        rng = np.random.default_rng(3104)
        solves = 0
        for _ in range(8):
            b = repair_case()
            a = b.hits.copy()
            a[5:] = rng.random((len(a) - 5, 2))
            x = repair.problem(b.weights, a, b.lexical, b.signs, 1., .2)
            for arm in repair.ARMS:
                case = repair.solve(x, (0, 1), arm)
                solves += case.proposals
                for share in [case.witness[0], *np.linspace(.50002, .99993, 51)]:
                    q = np.array([share, 1. - share])
                    scores = (a @ q + b.lexical) / .2
                    self.assertGreaterEqual(scores[0] - scores[1], repair.TARGET - 1.e-10)
                    value = margins(scores, b.signs)[0] - x.initial
                    if arm != 'human':
                        value += abs(share - .4)
                    if arm in ('rank', 'flat'):
                        value += guard(x.old, scores, flat=arm == 'flat')[0]
                    self.assertLessEqual(case.lower, value + 1.e-10)
                    if share == case.witness[0]:
                        self.assertAlmostEqual(case.upper, value, places=9)
        self.assertGreater(solves, 0)

    def test_unresolved_not_failure(self):
        x = two(1.)
        case = repair.solve(x, (0, 1), 'mass', limit=0)
        self.assertEqual(case.status, 'unresolved')
        with patch.object(repair, 'proposal', return_value=None):
            other = repair.solve(x, (0, 1), 'mass')
            self.assertEqual(other.status, 'unresolved')

    def test_fixed_lexical_offsets_and_outside_reach(self):
        b = repair_case()
        a = b.hits.copy()
        a[5, 0] = 1.
        lex = b.lexical.copy()
        lex[5] = 0.
        x = repair.problem(b.weights, a, lex, b.signs, 1., .1)
        self.assertEqual(repair.context(x)['possible_entries'], 1)
        self.assertEqual(repair.context(x)['mutable'], 1)
        np.testing.assert_array_equal(repair.scores(x, x.p), (a @ b.weights + lex) / .1)
        with self.assertRaises(ValueError):
            repair.problem(b.weights, -a, lex, b.signs, 1., .1)


def materials(src):
    # The shared FIT fixture contains invalid bytes after the last
    # permitted row, inside hidden pairs and after qrel query IDs.
    draw = deepcopy(src.draw)
    n = context.FIT
    draw['parents'] = dict(tf=context.LEXICAL)
    draw['order']['documents'] = context.IDENTITY['order']
    draw['sources']['collection.tsv'] = context.IDENTITY['corpus']
    signs = [[1, -1]] * n
    labels = encode(signs)[:-1] + b',[\xff]]'
    draw['files']['both.json'] = sha(labels)
    for count in (32, n):
        draw['prefixes'][str(count)]['labels'] = dict(both=sha(encode(signs[:count])))
    roots = np.r_[np.arange(n + 1), np.repeat(np.arange(n), 5)].astype('<u4')
    meta = dict(size=roots.nbytes, entries=len(roots), sha256=sha(roots))
    graph = dict(roots=meta, order=draw['order'], input_sha256=draw['sources'])
    census = encode(dict(run='f3001', **graph))
    draw['parents']['census'] = sha(census)
    assignment = encode(dict(run='ta3103', result=draw))
    data = {
        ('ta3103', 'receipt.json'): assignment,
        ('f3001', 'receipt.json'): census,
        ('f3001', 'roots.bin'): roots.tobytes(),
        ('ta3103', 'inputs.json'): src.inputs,
        ('ta3103', 'roles.json'): src.roles,
        ('ta3103', 'both.json'): labels,
        ('source', 'qrels.train.tsv'): src.qrels,
        ('source', 'queries.train.tsv'): src.queries,
    }
    hashes = {}
    for start, stop in [(0, 32), (32, n)]:
        name = f'block-{start}-{stop}.npz'
        count = stop - start
        qk = np.tile(np.arange(64, dtype='<i4'), (count, 1))
        dk = np.tile(np.arange(192, dtype='<i4'), (count, 5, 1))
        qw = np.zeros_like(qk, dtype='<f4')
        dw = np.zeros_like(dk, dtype='<f4')
        qw[:, :2] = [.25, .75]
        dw[:, :, 0] = [1., 2., 3., 4., 5.]
        dw[:, :, 1] = [.5, 1., .25, 1., 2.]
        stream = BytesIO()
        np.savez(stream, qk=qk, qw=qw, dk=dk, dw=dw, lex=src.raw[start:stop],
                 vectors=np.array([np.nan]), ties=np.array([0]))
        data['tb3101', name] = stream.getvalue()
        hashes[name] = sha(stream.getvalue())
    meta = dict(files=hashes, draw=sha(assignment), model=context.IDENTITY['model'],
                source=context.IDENTITY['source'])
    data['tb3101', 'receipt.json'] = encode(dict(result=meta))
    return data


class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = type('Data', (), {})
        binding.Binding.setUpClass.__func__(src)
        cls.src = src
        cls.data = materials(src)
        cls.pins = {k: sha(cls.data[k, 'receipt.json']) for k in ('ta3103', 'tb3101')}

    def collect(self, data):
        def fetch(run, name):
            return data[run, name]

        patches = dict(QUESTIONS=257, DOCUMENTS=1280, student=binding.fake_student)
        with patch.multiple(context, **patches), patch.dict(context.PINS, self.pins), \
                patch.object(grading, 'CENSUS', sha(self.data['f3001', 'receipt.json'])):
            return context.project(fetch, lambda ids: {p: self.src.documents[p] for p in ids},
                                   None, lambda _: ['x'])

    def test_exact_binding_and_folds(self):
        x = self.collect(self.data)
        np.testing.assert_array_equal(x.positions, self.src.expected)
        self.assertEqual(len(x.signs), 256)
        for seed in context.SEEDS:
            groups = np.random.default_rng(seed).permutation(256).reshape(4, 64)
            for i, ids in enumerate(groups):
                subset = context.training(seed, i, x)
                self.assertTrue(set(x.roots[ids]).isdisjoint(subset.roots))
                self.assertTrue(set(x.positions[ids].ravel()).isdisjoint(subset.positions.ravel()))
        alpha = self.alpha(subset)
        first = next(context.banks(subset, self.src.lex, alpha))
        self.assertEqual(first.impacts.shape, (960, 2))
        self.assertGreater(first.initial, 0.)
        self.assertEqual(first.pairs[0], (0, 1))

    @staticmethod
    def alpha(x):
        sem = (x.qw[:, None, :2] * x.dw[:, :, :2]).sum(axis=2).astype(float)
        return np.sqrt(sem.var(axis=1).mean() / x.lex.var(axis=1).mean())

    def test_reject_mismatches(self):
        for key in [('ta3103', 'both.json'), ('f3001', 'roots.bin'),
                    ('tb3101', 'block-32-256.npz'), ('source', 'queries.train.tsv')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.collect({**self.data, key: self.data[key] + b'!'})
        x = self.collect(self.data)
        repeated = x.roots.copy()
        repeated[1] = repeated[0]
        with self.assertRaises(ValueError):
            context.training(context.SEEDS[0], 0, x._replace(roots=repeated))
        subset = context.training(context.SEEDS[0], 0, x)
        wrong = subset._replace(positions=subset.positions[:, ::-1])
        with self.assertRaises(ValueError):
            next(context.banks(wrong, self.src.lex, self.alpha(subset)))
        with self.assertRaises(ValueError):
            next(context.banks(subset, self.src.lex, 1.01 * self.alpha(subset)))


def rehearsal():
    """Repeat the twelve-bank audit without any private inputs."""
    Isolation.setUpClass()
    case = Isolation('test_exact_binding_and_folds')
    source = case.collect(case.data)
    count = 0
    # Full lexical scoring and a direct two-coordinate sum are independent
    # of the restricted-position lookup and support index in banks().
    raw = case.src.lex.score(['x'], 1.).scores
    for seed in context.SEEDS:
        for fold in range(4):
            train = context.training(seed, fold, source)
            alpha = case.alpha(train)
            for i, bank in enumerate(context.banks(train, case.src.lex, alpha)):
                own = 5 * i
                order = np.r_[own:own + 5, 0:own, own + 5:960]
                sem = (train.dw[:, :, :2] * train.qw[i, :2]).sum(2).astype(float)
                temp = np.sqrt(sem.var(axis=1).mean())
                full = (sem.ravel() + alpha * raw[train.positions.ravel()]) / temp
                np.testing.assert_allclose(full[order], bank.old, rtol=1.e-13, atol=0.)
                count += len(order)
    case.assertEqual(count, 12 * 192 * 960)
    probes = {}
    for name, x in [('two_atom', two()), ('unit_temperature', two(1.))]:
        row = repair.diagnose(x)
        probes[name] = dict(counts=repair.summarize([row]), price=row['price'],
                            first_error=row['errors'][0])
    return dict(score_checks=count, probes=probes)


if __name__ == '__main__':
    unittest.main()
