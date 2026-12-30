"""Audit the teacher at a real top-ten cut, only previously scored TRAIN rows."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

from l4_kp_eval import frozen, load
from l4_kp_judge import cluster
from l4_run import ROOT, check, save, verify


def prefer(z, pos, low):
    a, b = z[pos], z[low]
    check(np.isfinite(a).all() and np.isfinite(b).all(), 'Unscored')
    return (a > b) | ((a == b) & (pos < low))


def audit(rows, scores, teacher):
    tally = Counter()
    comparisons = []
    groups = set()
    for i, r in enumerate(rows):
        pos, low = np.ix_(r['positive'], r['negative'])
        f = scores['F'][i]
        order = np.argsort(-f, kind='stable')
        rank = order.argsort()
        a, b = rank[pos], rank[low]
        good = (a < 10) & (b >= 10) & (b < 100)
        bad = (b < 10) & (a >= 10) & (a < 100)
        pair = bad | good
        if pair.any():
            groups.add(r['group'])
        tally['eligible'] += int(pair.any())
        tally['high_miss_100'] += int((a >= 100).sum())
        tally['high_ten'] += int((a < 10).sum())
        tally['low_ten'] += int((b < 10).sum())
        tally['unknown_ten'] += 10 - int((a < 10).sum() + (b < 10).sum())
        tally['F_right'] += int(good.sum())
        tally['F_wrong'] += int(bad.sum())
        t, blank, swap = [prefer(z, pos, low) for z in teacher[:, i]]
        boosted = np.logical_and(teacher[0, i, pos] > teacher[0, i, low],
                                 np.any(teacher[1:, i, pos] <= teacher[1:, i, low], axis=0))
        differences = []
        for name, won in [('F', a < b), ('blank', blank), ('swap', swap)]:
            fixed = pair & t & ~won
            harmed = pair & ~t & won
            for key, mask in [('fixed', fixed), ('harmed', harmed)]:
                tally[f'{name}_{key}'] += int(mask.sum())
                tally[f'{name}_{key}_boosted'] += int((mask & boosted).sum())
            differences.append((int(fixed.sum()) - int(harmed.sum())) / max(1, pair.sum()))
        comparisons.append(differences)
        lex = prefer(scores['bm25'][i], pos, low)
        sem = prefer(scores['sae'][i], pos, low)
        for name, mask in [('lex_flip_wrong', sem & (a > b)),
                           ('lex_flip_right', ~sem & (a < b)),
                           ('agree_bad', ~sem & ~lex), ('agree_good', sem & lex)]:
            hit = mask & (b < 10)
            tally[name] += int(hit.sum())
            tally[name + '_teacher_right'] += int((hit & t).sum())
        tally['all_top_low_pairs'] += int(((b < 10) & (a != b)).sum())
    paired = {k: cluster(d, rows) for k, d in zip(('F', 'blank', 'swap'),
                                                  np.array(comparisons).T, strict=True)}
    ok = len(groups) >= 8 and all(x[1] > 0 for x in paired.values())
    return dict(counts=dict(tally), paired=paired, groups=len(groups), gate=ok)


def main(out, pins):
    docs, rows, q, d = load(pins[:4])
    check(all(not x['dev'] for x in rows + docs), 'Fit only')
    scores, *_ = frozen(docs, rows, q, d)
    src = verify(ROOT / 'runs' / pins[4], pins[5])
    with np.load(src / 'judgments.npz', allow_pickle=False) as f:
        result = audit(rows, scores, f['scores'])
    save(out / 'summary.json', result)


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2:])
