"""Bounded, local-only rank accounting rehearsal; no experiment inputs."""

import json
import signal
import time

import numpy as np

from l3_dense_readout import BLOCK, Corpus, Judgments, Queries, score
from l3_dense_screen import BETA, peak, sha
from l3_rank_trace import ABSENT, CENSORED, summary, topics
from l3_supply import require
from l3_train_dry import N, ORDER, SEED, lexical, semantic
from l3_train_heads import ALPHA, SPARSE, Bank, ledger, score_one
from l3_train_pairs import NAMES, Panel, checked, report
from l3_train_readout import project


def direct(old, new, values, ids, grades, *, sparse):
    require(old == {k: v for k, v in new.items() if k != 'trace'}, 'Primary field drift')
    expected = []
    unknown = np.ones(N, dtype=bool)
    unknown[ids] = False
    rest = values[unknown]
    for p, g in sorted(zip(ids, grades, strict=True)):
        s = values[p]
        counts = ABSENT
        if not sparse or s > 0:
            ahead = int((rest > s).sum())
            outside = CENSORED if ahead >= 100 else (ahead, int((rest == s).sum()))
            counts = (int((values[ids] > s).sum()), int((values[ids] == s).sum()) - 1,
                      *outside)
        expected.append((p, g, counts))
    require(tuple(expected) == new['trace'], 'Independent rank mismatch')
    peak()


def run():
    start = time.monotonic()
    rng = np.random.default_rng(SEED)
    idx, (lex, terms) = semantic(rng), lexical()
    heads = np.stack([np.diag(rng.uniform(-.25, .25, 128)) for _ in range(42)])
    bank = Bank(heads, ALPHA)
    eye = np.eye(128)[:64]
    keys = np.arange(64)
    query_ids = np.array([23, 7])
    sparse, truth = [], []
    for i, topic in enumerate(query_ids):
        weights = np.arange(1, 65) / 64.
        args = (keys, weights[::-1] if i else weights, eye, eye)
        q = project(*args, heads)
        frozen = idx.hybrid(keys, q.weights[0], lex, terms, ALPHA, lexical_order=ORDER).scores
        # Plant observations near both cutoffs; do not optimize or fit.
        order = np.argsort(-frozen, kind='stable')
        ids = np.array([order[1], order[9], order[99], 1, N - 1, 37, N - 5])
        require(len(np.unique(ids)) == len(ids), 'Fixture overlap')
        grades = np.array([3, 2, 2, 3, 1, 0, 1])
        truth.append((ids, grades))
        inputs = (bank, idx, lex, ORDER, args, terms, ids, grades)
        old, new = score_one(*inputs), score_one(*inputs, trace=True)
        for j, name in enumerate(SPARSE):
            if name == 'sae':
                values = idx.score(keys, q.weights[0]).scores
            elif name == 'bm25':
                values = lex.score(terms, 1.).scores
            else:
                values = idx.hybrid(keys, q.weights[j], lex, terms, ALPHA,
                                    lexical_order=ORDER).scores
            direct(old[name], new[name], values, ids, grades, sparse=True)
        sparse.append((topic, new))

    u = 2301297
    slot = np.arange(N, dtype='<i4') % u
    first = np.arange(u, dtype='<i4')
    docs = rng.choice(np.array([-.5, .5], dtype='f4'), (u, 4))
    vectors = np.eye(4, dtype='f4')[:2]
    blocks = [(i, docs[i:i + BLOCK]) for i in range(0, u, BLOCK)]
    corpus = Corpus(ORDER, slot, first, dict(slot=sha(slot), first=sha(first)),
                    tuple(sha(v) for _, v in blocks))
    queries = Queries(query_ids, vectors, sha(vectors), (terms, terms))
    judgments = Judgments(ORDER, query_ids, truth)
    args = corpus, blocks, queries, judgments, lex
    old, signed = [score(*args, lexical_order=ORDER, beta=BETA, trace=x) for x in (False, True)]
    for i, (ids, grades) in enumerate(truth):
        d = docs[slot, i].astype(float)
        for name, values in [('dense', d), ('dense_bm25', d + BETA * lex.score(terms, 1.).scores)]:
            direct(old[i][1][name], signed[i][1][name], values, ids, grades, sparse=False)

    ledgers = {}
    for name in NAMES:
        dense = name.startswith('dense')
        rows = signed if dense else sparse
        ledgers[name] = ledger([(i, r[name]) for i, r in rows], query_ids, dense=dense)
    panel = Panel(query_ids, np.array([3, 9]), ledgers)
    checked(panel)
    effects, changes = topics(sparse, signed, panel)
    primary = report(panel, slice(None), 34021)
    audit = summary(effects, panel.roots, slice(None), primary)
    elapsed = time.monotonic() - start
    require(elapsed < 120, 'Synthetic runtime')
    return dict(synthetic=True, numpy=np.__version__, seed=SEED, positions=N,
                slots=u, width=4, systems=len(NAMES), topics=len(query_ids),
                items_checked=len(NAMES) * sum(len(ids) for ids, _ in truth),
                coverage_changes=changes.tolist(), component_sha256=sha(effects),
                draws=audit['draws'], elapsed=elapsed, peak_bytes=peak())


if __name__ == '__main__':
    signal.alarm(120)
    print(json.dumps(run(), allow_nan=False, sort_keys=True))
