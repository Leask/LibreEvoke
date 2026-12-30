"""Seal a label-free dense reference in canonical full-collection order."""

from pathlib import Path
import sys

import numpy as np

from l4_dense import embed, load
from l4_ps_encode import data
from l4_run import check, save


def main(out):
    docs, rows = data()
    texts = [d['text'] for d in docs]
    queries = [r['query'] for r in rows if r['dev']]
    encode, revision = load()
    cosines = []
    for batch in (queries[:8], texts[:8]):
        solo = np.vstack([encode([t]) for t in batch])
        cosines.extend((solo * encode(batch)).sum(1).tolist())
    check(min(cosines) >= .998, 'Batch probe')
    scores = embed(encode, queries) @ embed(encode, texts).T
    check(scores.shape == (96, 2404) and np.isfinite(scores).all(), 'Dense shape')
    np.save(out / 'dense.npy', scores, allow_pickle=False)
    save(out / 'summary.json', dict(model=revision, min_cosine=min(cosines)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
