"""Conceal one known positive on the original a5401 fitting rows."""

from collections import Counter
import json

import numpy as np

from l1_encode import check
from l2_evidence_supply import norm, roster
from l2_fiqa_run import parent, run, save
from l2_impact import correction
from l2_impact_fit import SLATES
from l2_impact_slates import SOURCE
from l2_partner import K
from l2_view_anchor import DOMAINS
from l2_views import manifest


def merge(doc, score, hidden):
    """The best K after insertion are a subset of the old K plus this row."""
    n = len(doc)
    check(K <= hidden < n and n > K + 1 and n == len(set(doc)), 'Concealment')
    pool = np.r_[0:K, hidden]
    take = pool[np.lexsort((doc[pool], -score[pool]))[:K]]
    return np.r_[take, np.delete(np.arange(K, n), hidden - K)]


def quantify(doc, score, lex, tau, text, count):
    check(tau > 0. and np.isfinite(score).all() and np.isfinite(lex).all(), 'Scores')
    check(len(doc) == len(score) == len(lex) and len(doc) > K, 'Columns')
    z = score / tau
    base = correction(z[None, :], np.ones((1, len(z)), bool))[0]
    count['questions'] += 1
    count['actual_down'] += int((base[:K] < -1.e-9).any())
    count['actual_multi_down'] += int((base[:K] < -1.e-9).sum() >= 2)
    if len(doc) == K + 1:
        return []
    count['multiple'] += 1
    if len({norm(text[i]) for i in doc}) != len(doc):
        count['alias_excluded'] += 1
        return []
    count['eligible'] += 1
    rows = np.stack([merge(doc, score, j) for j in range(K, len(doc))])
    change = correction(z[rows], np.ones_like(rows, dtype=bool))
    cases = []
    for j, (order, shift) in enumerate(zip(rows, change, strict=True), K):
        count['omissions'] += 1
        if j not in order[:K]:
            continue
        count['entered'] += 1
        down = shift[:K] < -1.e-9
        subset = order[:K][down]
        if j not in subset:
            continue
        count['pushed'] += 1
        mass = -float(shift[order == j].item())
        count['mass'] += mass
        if len(subset) < 2:
            continue
        count['contested'] += 1
        count['contested_mass'] += mass
        cases.append(dict(docs=doc[subset].tolist(), hidden=int(doc[j]), mass=mass,
                          hybrid=score[subset].tolist(), lexical=lex[subset].tolist(),
                          below=bool(score[j] < score[subset].max())))
    if cases:
        count['groups'] += 1
        count['below'] += int(any(row['below'] for row in cases))
    return cases


def qualifies(counts):
    return (sum(c['groups'] for c in counts) >= 128 and sum(c['groups'] >= 24 for c in counts) >= 2
            and sum(c['below'] for c in counts) >= 32)


def experiment(out):
    home, _ = parent('u5401', SOURCE)
    root, meta = parent('a5401', SLATES)
    check(meta['parent'] == SOURCE, 'Provenance')
    roles = json.loads((home / 'roles.json').read_text())
    qs, gold, _ = roster()
    text, _ = manifest()
    counts = {k: Counter() for k in DOMAINS}
    cases, seen = [], set()
    with np.load(root / 'slates.npz', allow_pickle=False) as archive:
        folds = archive['folds']
        idx = np.flatnonzero(folds != 0)
        check(np.array_equal(folds, roles['folds']) and len(idx) == 1842, 'Split')
        doc, score, lex, tau = (archive[key][0, idx] for key in ('doc', 'frozen', 'lex', 'tau'))
        check(np.array_equal(archive['ids'][idx], np.asarray(roles['ids'])[idx]), 'Order')
        check(np.array_equal(archive['groups'][idx], np.asarray(roles['groups'])[idx]), 'Group')
        valid = archive['valid'][idx]
    for a, i in enumerate(idx):
        source, key, group = [roles[k][i] for k in ('sources', 'ids', 'groups')]
        check(group not in seen and source == qs[key]['subset'] and roles['gold'][i] == gold[key], 'Role')
        seen.add(group)
        mask = valid[a]
        items = doc[a, mask]
        check(items[K:].tolist() == gold[key] and len(set(items)) == len(items), 'Known positives')
        trials = quantify(items, score[a, mask], lex[a, mask], tau[a], text, counts[source])
        if trials:
            cases.append(dict(source=source, key=key, group=group, trials=trials))
    total = sum(counts.values(), Counter())
    check(all(c['questions'] == 614 for c in counts.values()), 'Balance')
    check(len(cases) == total['groups'] and total['actual_down'] == 723, 'Original conflict')
    h = save(out / 'contests.json', cases)
    return dict(parent=SLATES, files={'contests.json': h}, counts=counts, total=total,
                summary=dict(contested=len(cases), strict=total['below'], teacher=qualifies(list(counts.values()))))


if __name__ == '__main__':
    run('L2.63a-conceal', experiment)
