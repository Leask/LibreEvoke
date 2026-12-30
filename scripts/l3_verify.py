"""Independent gates for a fixed set of full-retrieval tables."""

import hashlib
import json

import numpy as np

from l3_attribution import clustered, interval

FIELDS = ('ndcg', 'recall', 'coverage', 'strict')
ARMS = ('Token', 'Band', 'WeMM_BM25', 'WeMM', 'Hybrid', 'Lexical', 'Semantic')
REFERENCE = '034ba6bdbbb45cdb5154209ad3ea4737e068eb686793a58c0d0c6248814e8a7c'


def manifest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify(tables, groups, draws, meta, *, frozen_groups):
    np.testing.assert_array_equal(groups, frozen_groups)
    if set(tables) != set(ARMS) or set(meta['table_sha']) != set(ARMS):
        raise ValueError('Reference coverage')
    for k, x in tables.items():
        if (x.shape != (len(groups), len(FIELDS)) or not np.isfinite(x).all()
                or x.min() < 0. or x.max() > 1. + 1.e-12
                or hashlib.sha256(np.ascontiguousarray(x)).hexdigest() != meta['table_sha'][k]):
            raise ValueError('Reference values: ' + k)
        np.testing.assert_allclose(x.mean(0), [meta['means'][k][m] for m in FIELDS],
                                   atol=1.e-12, rtol=0.)
    pairs = {a + '_vs_' + b: (a, b) for i, a in enumerate(ARMS) for b in ARMS[i + 1:]}
    if set(meta['differences']) != set(pairs):
        raise ValueError('Missing comparison')
    for name, (a, b) in pairs.items():
        change = tables[a] - tables[b]
        samples = clustered(change, groups, draws)
        for i, field in enumerate(FIELDS):
            old = meta['differences'][name][field]
            v = change[:, i]
            if old['wins'] != (v > 1.e-9).sum() or old['losses'] != (v < -1.e-9).sum():
                raise ValueError('Win or loss count')
            np.testing.assert_allclose([old['mean'], *old['ci']], [v.mean(), *interval(samples[:, i])],
                                       rtol=0., atol=1.e-12)
