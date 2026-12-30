"""Recover an audit-only WeMM order. Never expose it to a student."""

import json
from pathlib import Path
import sys

import numpy as np

from l4_dense import embed, load
from l4_kp_eval import collection, measure
from l4_run import ROOT, check, save, sha, verify
from l4_score import LEX, lexical, traverse


PIN = '21c527556a14d79bcab19a096e0d22ddb43b7f75bfbe20c58073057088d05a3a'


def replay(src, rows, matrix, bm):
    check(matrix.shape == bm.shape and np.isfinite(matrix).all(), 'Scores')
    for name, scores in [('dense', matrix), ('dense_bm25', matrix + LEX * bm)]:
        old = np.load(src / (name + '.npy'), allow_pickle=False)
        check(np.array_equal(measure(scores, rows), old), 'Metric drift')
    return np.argsort(-matrix, axis=1, kind='stable').astype(np.int32)


def main(out):
    src = verify(ROOT / 'runs/i02', PIN)
    for old in (src.parent / 'src').glob('*.py'):
        check(sha(old) == sha(Path(__file__).with_name(old.name)), 'Source drift')
    docs, panel, *_ = collection(True)
    rows = [r for r in panel if not r['dev']]
    check(len(rows) == 137 and len(docs) == 5583, 'Cohort')
    queries = [r['query'] for r in rows]
    texts = [d['text'] for d in docs]
    encode, model = load()
    check(model == json.loads((src / 'summary.json').read_text())['model'], 'Model')
    probes = []
    for batch in (queries[:8], texts[:8]):
        solo = np.vstack([encode([t]) for t in batch])
        probes.extend((solo * encode(batch)).sum(1).tolist())
    check(min(probes) >= .998, 'Batch probe')
    matrix = embed(encode, queries) @ embed(encode, texts).T
    bm, _ = traverse(*lexical(queries, texts))
    order = replay(src, rows, matrix, bm)
    np.save(out / 'order.npy', order, allow_pickle=False)
    save(out / 'summary.json', dict(parent=PIN, model=model, shape=list(order.shape),
                                    cosine=min(probes), matching_metrics=2 * len(rows) * 3))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
