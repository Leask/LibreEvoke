"""Post-lock cross-check; no training, new arm or change to promotion gates."""

import json

import numpy as np

from l1_encode import check, digest, write_json
from l11_metrics import SEEDS, interval
from l12_rank import OUT, predict, read
from l12_witness import source


def check_panel(split, selection, audit):
    # Reconstruct relevance and denominators without stored candidate labels.
    data = read(split)
    name = selection['arm']
    db = source('panel' if split == 'dev' else split)
    queries = [q for q in db['query'] if split != 'dev' or q['split'] == split]
    check(len(queries) == len(data['ids']), 'Query alignment')
    truth = [q['grades'] if 'grades' in q else dict.fromkeys(q['pos'], 1) for q in queries]
    keep = np.array([any(t.values()) for t in truth])
    discounts = 1 / np.log2(np.arange(2, 12))

    def dcg(grades):
        return sum(value * w for value, w in zip(grades, discounts))

    def ndcg(scores):
        result = []
        for i, (row, ids, t) in enumerate(zip(scores, data['ids'], truth)):
            order = sorted(range(len(row)), key=lambda j: (-float(row[j]), int(ids[j])))
            if keep[i]:
                result.append(dcg(t.get(int(ids[j]), 0) for j in order[:10])
                              / dcg(sorted(t.values(), reverse=True)))
            else:
                result.append(0.)
        return np.array(result)

    with np.load(OUT / (split + '-pairs.npz')) as pairs:
        check(np.array_equal(keep, pairs['keep']), 'Exclusions')
        for k in ['raw', 'blend']:
            check(np.allclose(ndcg(data[k]), pairs[k], atol=1.e-7), k)
        # Supply neither teacher nor qrels to the deployed scorer.
        student = {k: data[k] for k in ('p', 'w', 'base')}
        student['m'] = np.zeros_like(data['m'])
        scores = np.mean([ndcg(predict(student, name, s)) for s in SEEDS], 0)
        check(np.allclose(scores, pairs[name], atol=1.e-7), 'Held-out score')
        delta = (scores - pairs['blend'])[keep]
        domain = data['domain'][keep]
        effect = float(np.mean([delta[domain == k].mean() for k in np.unique(domain)]))
        rows = audit['rows']
        check(abs(effect - (rows[name]['ndcg'] - rows['blend']['ndcg'])) < 1.e-7,
              'Macro nDCG')
        return dict(vs_blend=effect, ci=interval(delta, domain),
                    improved=int((delta > 1.e-8).sum()), harmed=int((delta < -1.e-8).sum()),
                    incomplete=int(((data['y'] > 0).sum(1) < data['total']).sum()),
                    all_scores_verified=True)


if __name__ == '__main__':
    lock = OUT / 'lock.json'
    selected = json.loads(lock.read_text())
    results = json.loads((OUT / 'audit.json').read_text())
    check(results['selection'] == digest(lock), 'Selection mismatch')
    cross = {k: check_panel(k, selected, v) for k, v in results['results'].items()}
    write_json(OUT / 'cross.json', cross)
    print(cross)
