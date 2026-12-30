"""Synthetic producer-to-reader contract. No cache, model or qrel access.

The Linux integration test needs the original L2/L3 scientific stack.
Only the data source for analyze() is replaced. No result directory,
package, receipt, reference score, or guard is changed in either stage.
"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy import sparse


N, M, KEYS = 531, 4099, 32768


def population():
    """Only shared IDs induce groups, not a lookup using the row number."""
    # 101 single positives face 947 negatives; 430 double positives
    # face 2,083. Share one ID on 288 edges and a second on 173.
    groups = np.arange(N) % 243
    owner, take, grade, take_for_group = [], [], [], []
    first = 0
    for i, group in enumerate(groups):
        positives = 1 if i < 101 else 2
        negatives = (9 + (i < 38)) if i < 101 else (4 + (i < 464))
        shared = int(i >= 243) + int(243 <= i < 416)
        ids = take_for_group[group][:shared] if shared else []
        ids += list(range(first, first + positives + negatives - shared))
        first += len(ids) - shared
        if not shared:
            take_for_group.append(ids)
        take.extend(ids)
        owner.extend([i] * len(ids))
        grade.extend([1] * positives + [0] * negatives)
    return groups, dict(owner=np.array(owner), take=np.array(take),
                        grade=np.array(grade), docid=np.arange(3530))


def matrices(rng):
    # Use non-dyadic shifts on FP32-origin inputs. Add duplicated scores
    # and different lexical lengths, including rows with no lexical keys.
    base = rng.uniform(.03, .2, size=(N, 68)).astype('f4').astype(float)
    base[:, 64:] *= np.arange(4) < np.arange(N)[:, None] % 5
    keys = np.r_[np.arange(64) * 467, KEYS + np.arange(4)]
    dims = KEYS + 4

    def query(v):
        r, c = np.nonzero(v)
        return sparse.csr_matrix((v[r, c], (r, keys[c])), shape=(N, dims))

    arms = dict(Hybrid=query(base))
    arms['Semantic'] = query(base * (keys < KEYS))
    arms['Lexical'] = query(base * (keys >= KEYS))
    for name in ('Token', 'Band'):
        shift = rng.uniform(-.24, .24, size=(N, 64))
        shift -= np.average(shift, axis=1, weights=base[:, :64])[:, None]
        changed = base.copy()
        changed[:, :64] *= 1. + shift
        arms[name] = query(changed)
    x = rng.uniform(.01, .15, size=(68, M)).astype('f4')
    x[rng.random(x.shape) > .043] = 0.
    x[:, ::211] = x[:, :1]
    r, c = np.nonzero(x)
    post = sparse.csr_matrix((x[r, c], (keys[r], c)), shape=(dims, M)).astype(float)
    slots = np.arange(M) % (M - 13)
    return arms, post, shift, slots


def synthetic_teacher(rng, labels, slots):
    """Put known positives near some queries without selecting any winners."""
    from l3_reference_slots import compare

    docs = rng.standard_normal((int(slots.max()) + 1, 4096), dtype=np.float32)
    queries = rng.standard_normal((N, 4096), dtype=np.float32)
    for row in (queries, docs):
        row /= np.linalg.norm(row, axis=1, keepdims=True)
    for i, (ids, grades, _) in enumerate(labels[:24]):
        queries[i] = docs[slots[ids[grades == 3][0]]]
    query64 = queries.astype(float)
    blocks = np.split(docs, [32, 256, *range(512, len(docs), 512)])
    scores = np.hstack([query64 @ b.astype(float).T for b in blocks])
    result = compare(queries, blocks, scores)
    if result['cells'] != N * len(docs):
        raise ValueError('Incomplete score matrix')
    print('Synthetic inner products', result, flush=True)
    return queries, blocks, scores


class Fixture(unittest.TestCase):
    def test_shape(self):
        groups, data = population()
        self.assertEqual(len(np.unique(groups)), 243)
        self.assertEqual(len(data['owner']), 3991)
        self.assertEqual(data['grade'].sum(), 961)
        owner, take = data['owner'], data['take']
        self.assertEqual(len(set(zip(owner, take))), len(owner))
        np.testing.assert_array_equal(np.unique(take), data['docid'])
        component = {}
        for i, doc in zip(owner, take, strict=True):
            self.assertEqual(component.setdefault(doc, groups[i]), groups[i])
        self.assertEqual(len(np.unique([take[owner == i][0] for i in range(N)])), 243)
        yes = np.bincount(owner, weights=data['grade'])
        self.assertEqual(yes @ (np.bincount(owner) - yes), 5113)
        arms, post, _, slots = matrices(np.random.default_rng(88043002))
        self.assertTrue(post.has_canonical_format)
        self.assertEqual(len(np.unique(slots)), M - 13)
        np.testing.assert_array_equal(np.diff(arms['Semantic'].indptr), np.full(N, 64))
        self.assertEqual(set(np.diff(arms['Lexical'].indptr)), set(range(5)))


@unittest.skipUnless(os.environ.get('L3_HANDOFF') == '1', 'Opt-in Linux frozen packages')
class Handoff(unittest.TestCase):
    def test_complete_chain(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(len(os.sched_getaffinity(0)), 1)
        from scipy.optimize import linprog, OptimizeWarning
        from l2_answer_metrics import reference
        from l2_projection_budget import budget, interval
        from l2_projection_reduce import fingerprint
        from l2_reference_input import gold
        from l2_reference_score import ARMS, FIELDS, calibrate, evaluate
        from l3_joint_run import analyze
        from l3_judgment_gap import replay as sensitivity
        from l3_paired import paired
        from l3_reference_crosscheck import replay
        from l3_reference_slots import compare
        from l3_target_credit import replay as attribution
        from l3_verify import verify

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'Unrecognized options', OptimizeWarning)
            ready = linprog([1.], method='highs-ds', options={'threads': 1})
        self.assertTrue(ready.success)
        group, data = population()
        labels = gold(data)
        rng = np.random.default_rng(88043002)
        queries, post, band, slots = matrices(rng)
        vectors, blocks, dense = synthetic_teacher(rng, labels, slots)
        with self.assertRaisesRegex(ValueError, 'Dot product differs'):
            compare(vectors, [blocks[0][::-1], *blocks[1:]], dense)
        q = queries['Hybrid']
        visits, _ = budget(q, post.T)
        calibration = calibrate(dense, slots, queries['Lexical'], post)
        scale = calibration['scale']
        expected = {}
        for name, rows in queries.items():
            scores = (rows @ post).toarray()
            expected[name] = np.stack([reference(row, *truth)[[0, 1, 2, 5]]
                                       for row, truth in zip(scores, labels, strict=True)])
        tables = evaluate(dense, slots, queries, post, labels, scale, expected)
        draws = np.random.default_rng(28201).integers(243, size=(4096, 243))
        meta = dict(
            means={k: dict(zip(FIELDS, tables[k].mean(0), strict=True)) for k in ARMS},
            table_sha={k: fingerprint([tables[k]]) for k in ARMS},
            differences={a + '_vs_' + b: interval(tables[a] - tables[b], group, draws)
                         for i, a in enumerate(ARMS) for b in ARMS[i + 1:]})
        self.assertEqual(len(meta['differences']), 21)
        verify(tables, group, draws, meta, frozen_groups=group.copy())
        with self.assertRaises(AssertionError):
            verify(tables, group, draws, meta, frozen_groups=np.roll(group, 1))
        inputs = (q, queries['Token'], post, labels, dense, slots)
        checked = replay(*inputs, tables, scale, band, width=64)
        self.assertEqual(checked['checked'], 14868)
        np.testing.assert_allclose(checked['energy'], [calibration['dense_energy'],
                                                      calibration['lexical_energy']],
                                   atol=0., rtol=1.e-12)
        wrong = {name: x.copy() for name, x in tables.items()}
        wrong['WeMM'][0, 2] += .1
        with self.assertRaisesRegex(ValueError, 'Score mismatch: WeMM row 0'):
            replay(*inputs, wrong, scale, band, width=64)
        print('Verified synthetic scores', checked, flush=True)

        prepared = (*inputs, np.arange(M) % 7 == 0, np.bincount(slots) > 1,
                    tables, visits, scale, group, draws)
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temp:
            folder = Path(temp)
            with patch('l3_joint_run.prepare', return_value=prepared) as prepare:
                info = analyze(folder, 'synthetic-only')
            prepare.assert_called_once_with('synthetic-only')
            self.assertEqual(info['summary']['positives'], 961)
            records = [json.loads(s) for s in (folder / 'topics.jsonl').read_text().splitlines()]
            stats = json.loads((folder / 'stats.json').read_bytes())
        self.assertEqual(len(records), N)
        credit = attribution(prepared, records)
        overlap = {k: paired(records, group, draws, k) for k in (10, 100)}
        stress = sensitivity(prepared)
        self.assertEqual(len(credit), 8)
        self.assertEqual(len(stress), 2)
        for student, teacher in [('Token', 'WeMM'), ('Hybrid', 'WeMM_BM25')]:
            panel = stress[f'{teacher}_minus_{student}']
            for k, metric in ((10, 'ndcg10'), (100, 'recall100')):
                ledger = stats[student + str(k)]
                self.assertAlmostEqual(ledger['net']['mean'], panel[metric]['observed']['mean'])
                if student == 'Token':
                    self.assertGreater(ledger['all_Simplex']['feasible_topics'], 0)
                    for view in overlap[k].values():
                        total = sum(v['mean'] for v in view['categories'].values())
                        self.assertAlmostEqual(total, ledger['opportunity']['mean'])
                        self.assertEqual(view['draws'] + view['excluded'], len(draws))
        json.dumps([credit, overlap, stress], allow_nan=False)
        print('Verified synthetic witnesses', len(credit), len(stress), flush=True)


if __name__ == '__main__':
    unittest.main()
