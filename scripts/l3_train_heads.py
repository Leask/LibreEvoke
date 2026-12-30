"""Bind the locked TRAIN matrix identities to their independent score columns."""

from hashlib import sha256
from io import BytesIO
from typing import NamedTuple

import numpy as np

from l3_supply import require
from l3_train_audit import PINS, folder
from l3_train_pairs import Ledger, NAMES, SEEDS
from l3_train_readout import blocks, project, summarize


LEARNED = NAMES[5:]
SPARSE = ('frozen', *LEARNED, 'sae', 'bm25')
ALPHA = .004739119311605699


class Bank(NamedTuple):
    weights: np.ndarray
    alpha: float


def validate(record, load):
    require(record['scale'] == dict(alpha=ALPHA, temperature=.04434809967191162)
            and record['steps_per_fit'] == 64 and record['features'] == PINS['tb3101']
            and record['draw'] == PINS['ta3103'], 'Fit lineage')
    files = record['files']
    require(set(record['fits']) == set(LEARNED)
            and set(files) == {name + ext for name in LEARNED for ext in ('.npy', '.json')}
            and set(record['schedules']) == set(map(str, SEEDS))
            and len(set(record['schedules'].values())) == len(SEEDS), 'Fit inventory')
    weights = []
    for name in LEARNED:
        meta = record['fits'][name]
        require(type(meta['protect']) is bool and type(meta['seed']) is int
                and name == f"{meta['seed']}-{int(meta['protect'])}-{meta['arm']}",
                'Head identity')
        key = name + '.npy'
        raw = load(key)
        require(sha256(raw).hexdigest() == files[key], 'Parameter digest')
        param = np.load(BytesIO(raw), allow_pickle=False)
        require(param.shape == (128, 128) and param.dtype == np.float64
                and np.isfinite(param).all(), 'Parameter type')
        radius = np.linalg.norm(param, ord=2)
        require(radius <= .25 + 1e-12 and abs(radius - meta['norm']) <= 1e-12,
                'Spectral constraint')
        weights.append(param)
    stacked = np.stack(weights)
    stacked.flags.writeable = False
    return Bank(stacked, ALPHA)


def trained(base):
    """For a later authorized readout; no private training rows are needed."""
    path, record = folder(base, 'tc3101')
    return validate(record, lambda key: (path / key).read_bytes())


def score_columns(model, idx, lexical, order, inputs, terms, positions, grades, *, trace=False):
    """Return only research ledger fields. Grades enter after query projection."""
    view = project(*inputs, model.weights)
    stream = blocks(idx, view.keys, view.weights, lexical, terms, model.alpha,
                    lexical_order=order)
    metrics = summarize(stream, idx.n, positions, grades, trace=trace)
    require(len(metrics) == len(SPARSE), 'Score columns')
    for i, row in enumerate(metrics[:-2]):
        row.update(transport=float(view.transport[i]), relative_l2=float(view.relative_l2[i]))
    return tuple((SPARSE[i], row) for i, row in enumerate(metrics))


def score_one(model, idx, lexical, order, inputs, terms, positions, grades, *, trace=False):
    return dict(score_columns(model, idx, lexical, order, inputs, terms, positions, grades,
                              trace=trace))


def ledger(rows, topics, *, dense=False):
    """Bind saved row identities before combining score systems or resampling."""
    ordered = np.asarray([ordinal for ordinal, _ in rows])
    require(ordered.dtype.kind in 'iu' and np.array_equal(ordered, topics)
            and np.unique(ordered).size == len(ordered), 'Outcome order')

    def column(name):
        return np.asarray([row[name] for _, row in rows])

    work = None if dense else np.column_stack((
        column('semantic_visits'), column('lexical_visits')))
    return Ledger(ordered, np.column_stack((column('ndcg10'), column('recall100'))),
                  column('judged10'), column('no_gain'), column('no_useful'),
                  column('eligible'), work)
