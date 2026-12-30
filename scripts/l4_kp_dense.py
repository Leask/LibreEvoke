"""Held TRAIN topics: produce WeMM references only, never supervision."""

from pathlib import Path
import sys

import numpy as np

from l4_dense import embed, load
from l4_kp_eval import collection, measure
from l4_run import check, save
from l4_score import LEX, lexical, traverse


def main(out, cohort='dev'):
    check(cohort in ('dev', 'fit'), 'Reference cohort')
    docs, panel, _, _, items = collection(True)
    if cohort == 'fit':
        items = [r for r in panel if not r['dev']]
        check(len(items) == 137 and len(docs) == 5583, 'Full fit reference')
    queries = [r['query'] for r in items]
    texts = [r['text'] for r in docs]
    encode, model = load()
    cosines = []
    for batch in (queries[:8], texts[:8]):
        solo = np.vstack([encode([t]) for t in batch])
        cosines.extend((solo * encode(batch)).sum(1).tolist())
    check(min(cosines) >= .998, 'Batch probe')
    dense = embed(encode, queries) @ embed(encode, texts).T
    bm, _ = traverse(*lexical(queries, texts))
    scores = {}
    for name, matrix in [('dense', dense), ('dense_bm25', dense + LEX * bm)]:
        values = measure(matrix, items)
        scores[name] = values.mean(0).tolist()
        np.save(out / (name + '.npy'), values, allow_pickle=False)
    import torch

    save(out / 'summary.json', dict(model=model, documents=len(texts), queries=len(items),
                                    metrics=scores, min_cosine=min(cosines),
                                    peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
