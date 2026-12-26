"""Post hoc L1 cost concentration, not a pruning or selection experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_delta import original_data, restored
from l1_encode import MODELS, digest, write_json
from l1_rank import N, encoded, lexical, panels, read, require
from ng88_math import prune


def concentration(docs, queries, train, val):
    """Decompose sum of touched list lengths; select heads without validation."""
    require(len(set(train + val)) == len(train) + len(val), 'overlapping panels')
    width = docs.shape[1]

    def counts(matrix):
        matrix = matrix.tocsr(copy=False)
        matrix.sort_indices()
        require(matrix.has_canonical_format and matrix.shape[1] == width,
                'ambiguous posting identity')
        return np.bincount(matrix.indices, minlength=width).astype(np.int64)

    df = counts(docs)
    train_work = df * counts(queries[train])
    live = np.flatnonzero(df)
    budget = (len(live) + 99) // 100

    def head(values):
        # live is in ascending coordinate order, the secondary key for ties.
        return live[np.argsort(-values[live], kind='stable')[:budget]]

    heads = dict(df10pct=np.flatnonzero(df * 10 >= docs.shape[0]),
                 top_df=head(df), top_train_work=head(train_work))
    val_work = df * counts(queries[val])
    require(df.sum() and train_work.sum() and val_work.sum(), 'empty counts')

    def shares(ids):
        return dict(size=len(ids), postings=float(df[ids].sum() / df.sum()),
                    train=float(train_work[ids].sum() / train_work.sum()),
                    validation=float(val_work[ids].sum() / val_work.sum()))

    return dict(postings=int(df.sum()), live=len(live), work=int(val_work.sum()),
                mean=float(val_work.sum() / len(val)),
                **{key: shares(ids) for key, ids in heads.items()})


def analyze(args, original):
    questions, _, val = panels(args.input)
    train = [i for i, q in enumerate(questions) if q['split'] == 'fit']
    if original:
        changes = original_data(args.original)
        docs = sparse.load_npz(args.original / 'bm25.npz')
        queries = sparse.load_npz(args.original / 'lexical-queries.npz')
        root = args.output / 'eval'
    else:
        docs, queries = lexical(args.input)
        root = args.evaluation
    result = {'bm25': concentration(docs, queries, train, val)}
    for name in MODELS:
        if original:
            docs = restored(args, changes, name, 'document', N)
            queries = restored(args, changes, name, 'query', len(questions))
        else:
            docs = encoded(args.prefix / name, 'document', N, name)
            queries = encoded(args.prefix / name, 'query', len(questions), name)
        for profile, d, q in [('full', None, None), ('compact', 384, 64)]:
            cost = concentration(prune(docs, d), prune(queries, q), train, val)
            receipt = read(root / name / profile / 'complete.json')
            rows = receipt['rows']
            total = cost['work'] + result['bm25']['work']
            require(cost['postings'] == receipt['stats']['semantic_postings']
                    and result['bm25']['postings'] == receipt['stats']['lexical_postings']
                    and cost['work'] == sum(r['work'] for r in rows['semantic'])
                    and total == sum(r['work'] for r in rows['fixed']), 'DF-work mismatch')
            result[name + '-' + profile] = cost
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('input', 'original', 'output', 'prefix', 'evaluation', 'report'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    require(not args.report.exists(), 'new output only')
    write_json(args.report, dict(
        source=digest(Path(__file__)), prefix=analyze(args, False),
        original=analyze(args, True)))
