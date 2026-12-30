"""Paired T2 TRAIN screening. No raw inputs, mining or model selection."""

from hashlib import sha256
from math import fsum
from typing import NamedTuple

import numpy as np

from l3_supply import require


SEEDS = (31011, 31013, 31019)
ARMS = ('coarse', 'blind', 'first', 'second', 'matched', 'both', 'noise')
BASE = ('frozen', 'sae', 'bm25', 'dense', 'dense_bm25')
NAMES = BASE + tuple(f'{s}-{p}-{a}' for s in SEEDS for p in (0, 1) for a in ARMS)
METRICS = ('ndcg10', 'recall100')


class Ledger(NamedTuple):
    topics: np.ndarray
    scores: np.ndarray  # N x 2, nDCG then recall
    judged: np.ndarray
    no_gain: np.ndarray
    no_useful: np.ndarray
    eligible: np.ndarray
    visits: np.ndarray | None  # N x 2: semantic, lexical. None for dense controls.


class Panel(NamedTuple):
    topics: np.ndarray
    roots: np.ndarray
    ledgers: dict[str, Ledger]


def checked(panel):
    ids, roots, ledgers = panel
    n = len(ids)
    require(ids.shape == roots.shape == (n,) and n > 1
            and ids.dtype.kind in 'iu' and roots.dtype.kind in 'iu'
            and ids.min() >= 0 and roots.min() >= 0 and np.unique(ids).size == n,
            'Role identity')
    require(set(ledgers) == set(NAMES), 'Incomplete panel')
    base = ledgers['frozen']
    for name in NAMES:
        row = ledgers[name]
        require(row.topics.dtype.kind in 'iu' and np.array_equal(row.topics, ids),
                'Ordinal mismatch')
        for x, shape in ((row.scores, (n, 2)), (row.judged, (n,))):
            require(x.shape == shape and x.dtype == np.float64 and np.isfinite(x).all()
                    and x.min() >= 0 and x.max() <= 1 + 1.e-12, 'Outcome')
        require(row.eligible.shape == (n,) and row.eligible.dtype.kind in 'iu'
                and row.eligible.min() >= 0 and row.eligible.max() <= 2303643,
                'Eligible population')
        for flag, ref in ((row.no_gain, base.no_gain), (row.no_useful, base.no_useful)):
            require(flag.shape == (n,) and flag.dtype == bool and np.array_equal(flag, ref),
                    'Different denominators')
        require(not (row.no_gain & ~row.no_useful).any()
                and not row.scores[row.no_gain, 0].any()
                and not row.scores[row.no_useful, 1].any()
                and not row.scores[row.eligible == 0].any()
                and not row.scores[row.judged == 0, 0].any(), 'Zero denominator')
        if name in ('dense', 'dense_bm25'):
            require(row.visits is None and (row.eligible == 2303643).all(), 'Signed reference')
            continue
        v = row.visits
        require(v is not None and v.shape == (n, 2) and v.dtype.kind in 'iu'
                and v.min() >= 0 and v.max() <= 2 ** 50, 'Visits')
        if name == 'sae':
            require(np.array_equal(v[:, 0], base.visits[:, 0]) and not v[:, 1].any(),
                    'SAE work')
        elif name == 'bm25':
            require(np.array_equal(v[:, 1], base.visits[:, 1]) and not v[:, 0].any(),
                    'Lexical work')
        else:
            require(np.array_equal(v, base.visits)
                    and np.array_equal(row.eligible, base.eligible), 'Support drift')


def _operands(ledgers, mask):
    frozen = {k: ledgers[k].scores[mask] for k in BASE}

    def group(protect, arm):
        return np.stack([ledgers[f'{s}-{protect}-{arm}'].scores[mask] for s in SEEDS])

    for p, prefix in ((1, 'protected'), (0, 'open')):
        arms = {a: group(p, a) for a in ARMS}
        both = arms['both']
        for name, ref in {**frozen, **arms}.items():
            if name != 'both':
                yield f'{prefix}:both-{name}', (both, -np.broadcast_to(ref, both.shape))
        yield f'{prefix}:matched-mean', (arms['matched'], -.5 * arms['first'], -.5 * arms['second'])
    yield 'both:protected-open', (group(1, 'both'), -group(0, 'both'))


def contrasts(ledgers, mask):
    """Per-seed diagnostics only. Do not sum rounded differences for the gate."""
    return {name: sum(parts) for name, parts in _operands(ledgers, mask)}


def _paired(parts):
    # A cyclic permutation of (1, 0, .2) gives a positive naive mean.
    # Sum signed scores before any subtraction can discard the low bits.
    raw = np.concatenate(parts, axis=0)
    _, n, k = raw.shape
    rows = raw.reshape(len(raw), -1).T
    topics = np.fromiter(map(fsum, rows), dtype=float, count=n * k)
    mean = [fsum(raw[:, :, j].flat) / (n * len(SEEDS)) for j in range(k)]
    return sum(parts), topics.reshape(n, k) / len(SEEDS), mean


def bootstrap(group, values, seed, repeats=4096):
    """Resample roots once per replicate; never give unequal roots equal topic mass."""
    labels, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    n = len(labels)
    require(n >= 2 and values.ndim == 2 and len(values) == len(group)
            and np.isfinite(values).all(), 'Paired input')
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, inverse, values)
    result = np.empty((repeats, values.shape[1]))
    generator = np.random.default_rng(seed)
    witness = sha256()
    for start in range(0, repeats, 128):
        size = min(128, repeats - start)
        selected = generator.integers(n, size=(size, n), dtype=np.int32)
        witness.update(selected.astype('<i4', copy=False).tobytes())
        multiplicity = np.stack([np.bincount(x, minlength=n) for x in selected]).astype(float)
        result[start:start + size] = (multiplicity @ totals) / (multiplicity @ counts)[:, None]
    return result, witness.hexdigest()


def describe(row, mask):
    y = row.scores[mask]
    out = dict(ndcg10=float(y[:, 0].mean()), recall100=float(y[:, 1].mean()),
               judged10=float(row.judged[mask].mean()), no_useful=int(row.no_useful[mask].sum()),
               no_gain=int(row.no_gain[mask].sum()), eligible=float(row.eligible[mask].mean()))
    if row.visits is not None:
        work = row.visits[mask].sum(axis=1, dtype=np.int64)
        out.update(mean=float(work.mean()), p95=int(np.sort(work)[(95 * len(work) - 1) // 100]))
    return out


def report(panel, mask, seed):
    group = panel.roots[mask]
    _, counts = np.unique(group, return_counts=True)
    pairs = {name: _paired(parts) for name, parts in _operands(panel.ledgers, mask)}
    values = np.concatenate([topics for _, topics, _ in pairs.values()], axis=1)
    rep, witness = bootstrap(group, values, seed)
    bounds = np.quantile(rep, [.025, .975], axis=0)
    terms = {}
    for i, (name, (x, _, mean)) in enumerate(pairs.items()):
        terms[name] = {}
        for j, metric in enumerate(METRICS):
            d = values[:, 2 * i + j]
            terms[name][metric] = dict(
                mean=mean[j], by_seed=x[:, :, j].mean(axis=1).tolist(),
                interval=bounds[:, 2 * i + j].tolist(),
                gains=float(d.clip(min=0).mean()), losses=float((-d).clip(min=0).mean()),
                better=int((d > 1.e-9).sum()), worse=int((d < -1.e-9).sum()),
            )
    return dict(
        topics=len(group), groups=len(counts), largest=int(counts.max()),
        effective=float(len(group) ** 2 / (counts @ counts)), seed=seed, draws=witness,
        means={name: describe(panel.ledgers[name], mask) for name in NAMES},
        differences=terms,
    )


def decision(depth, general, sensitivity):
    def retention(panel):
        return all(panel['protected:both-frozen'][k]['interval'][0] >= -.002 for k in METRICS)

    checks = dict(
        disclosure=depth['protected:both-blind']['ndcg10']['interval'][0] > 0,
        above_frozen=depth['protected:both-frozen']['ndcg10']['mean'] > 0,
        recall=depth['protected:both-frozen']['recall100']['interval'][0] >= -.002,
        retention=retention(general),
    )
    return dict(checks=checks, scale_screen=all(checks.values()),
                retention_sensitive=checks['retention'] != retention(sensitivity))


def screen(depth, general, fit_roots):
    """Caller authenticates roles, root identity, provenance and all model receipts."""
    checked(depth)
    checked(general)
    dr, gr = depth.roots, general.roots
    require(len(dr) == len(np.unique(dr)) == 1249 and len(gr) == 2048,
            'Depth and general shape')
    require(fit_roots.shape == (2048,) and fit_roots.dtype.kind in 'iu'
            and fit_roots.min() >= 0 and np.unique(fit_roots).size == len(fit_roots)
            and not np.intersect1d(dr, gr).size
            and not np.intersect1d(general.topics, depth.topics).size
            and not np.intersect1d(fit_roots, np.r_[dr, gr]).size, 'Role overlap')
    labels, counts = np.unique(gr, return_counts=True)
    require(len(labels) == 1814 and counts.max() == 233 and counts @ counts == 56108,
            'General geometry')
    a = report(depth, slice(None), 34021)
    b = report(general, slice(None), 34023)
    c = report(general, gr != labels[counts.argmax()], 34027)
    verdict = decision(a['differences'], b['differences'], c['differences'])
    return dict(depth=a, general=b, without_largest=c, **verdict)
