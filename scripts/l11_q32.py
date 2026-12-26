"""Follow-up to the original-text replay: cheap Q32 routing, no tuning."""

from pathlib import Path
import numpy as np

from l1_encode import check, write_json
from l11_metrics import Panel, cut, interval, macro, metrics, top, work
from l11_replay import recheck


def measure(panel, split):
    ids = panel.ids(split)
    domain = panel.domain[ids]
    all_q, docs = panel.vectors('slideon')
    query = all_q[ids]
    route = cut(query, 32)
    full = (query.astype('d') @ docs.T).toarray()
    scores = (route.astype('d') @ docs.T).toarray()
    selected = top(scores)
    final = np.full_like(full, np.finfo('d').min)
    touched = []
    for i, head in enumerate(selected):
        _, local, cost = recheck(docs, query[i], head)
        check(np.allclose(local, full[i, head], rtol=0, atol=1.e-8), 'recheck mismatch')
        final[i, head] = local
        touched.append(cost)
    gold = panel.gold[ids]
    ref = metrics(full, gold)
    result = metrics(final, gold)
    lost = np.count_nonzero((top(full, 10) != top(final, 10)).any(1))
    return dict(n=len(ids), ordered_top10_changes=int(lost),
                original={k: macro(v, domain) for k, v in ref.items()},
                reranked={k: macro(v, domain) for k, v in result.items()},
                paired_ci=interval(result['ndcg'] - ref['ndcg'], domain),
                full=float(work(query, docs).mean()), first=float(work(route, docs).mean()),
                forward=float(np.mean(touched)))


if __name__ == '__main__':
    write_json(Path('results/q32.json'), dict(
        dev=measure(Panel('panel'), 'dev'), transfer=measure(Panel('fresh'), 'transfer')))
