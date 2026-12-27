"""Replicate sign results; isolate endpoint and evidence selection."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT
from l114_score import aggregate, read
from l118_repeat import BLOCKS, NEW, REPORT, RUN, config
from l118_score import decision, dual, policies, replay, responses, summarize, verified
from l118_sign import STATES


def evidence(f, root):
    """Query-fold transfer, without treating repeated exposures as new data."""
    counts = []
    for i in range(len(NEW) * len(BLOCKS)):
        d = read(root / f'sign-{i}.npz')
        p = policies(d)
        counts.append(np.column_stack([d['state'], f['ids'], f['group'], d['target'],
                                       p['vote'], p['fit']]))
    state, q, g, c, n, u, v, vote, fit = np.vstack(counts).T
    out = {}
    for i, name in enumerate(STATES[1:], 1):
        use = state == i
        seen = use & (n > 0)
        directional = seen & (u != v)
        best = 1 + (v > u)
        positive = np.maximum(u, v) > 0
        out[name] = dict(total=int(use.sum()), queries=len(np.unique(q[use])),
                         groups=len(np.unique(g[use])), comparisons=int((use & (c > 0)).sum()),
                         seen=int(seen.sum()), positive=int((seen & positive).sum()),
                         harm=int((seen & (np.maximum(u, v) < 0)).sum()),
                         directional=int(directional.sum()),
                         original=int((directional & (best == 1)).sum()),
                         vote=int((directional & (best == vote)).sum()),
                         confirmed=int((directional & positive & (best == vote)).sum()),
                         fit=int((directional & (best == fit)).sum()))
    return out


def confirmations(d):
    same = d['state'] == d['confirm']
    vote = policies(d)['vote']
    # A tie, an uninformative pool or disagreement is not corroboration.
    move = same & (d['state'] == 7) & (vote == d['confirm_sign'])
    return same & (d['state'] == 6), move


def extras(f, d):
    row, hits, _ = responses(f, d)
    mask = d['state'] >= 2
    stay, move = confirmations(d)
    merged = d['merged'] == 6
    act = d['merged'] == 7
    vote = policies(d)['vote']
    info = {}
    output = {}

    def score(label, step):
        output[label] = dual(hits[np.arange(len(row)), step[row]])

    for name, active in [('confirmed', stay), ('pooled', merged)]:
        info[name] = int(active[row].sum())
        for s in (1, 2):
            score(name + str(s), active * s)
    for name, active, sign in [('agreed', move, vote), ('pooled_move', act, d['merged_sign']),
                               ('rule', d['state'] == 7, vote)]:
        info[name] = int(active[row].sum())
        score(name + '_chosen', active * sign)
        score(name + '_reverse', active * (3 - sign))
        fair = np.where(active[row], hits[:, 1:].mean(1), hits[:, 0])
        output[name + '_fair'] = dual(fair)
    a, b, c, e = d['near']
    for name, up, down in [('receiver', a, d['down']), ('donor', d['up'], b), ('pair', c, e)]:
        changed = mask & ((up != d['up']) | (down != d['down']))
        info[name] = int(changed[row].sum())
        _, table, _ = responses(f, dict(d, up=up, down=down))
        output[name + '_bound'] = dual(np.where(mask[row], table.any(1), table[:, 0]))
        output[name + '_fixed'] = dual(np.where(mask[row], table[:, 1], table[:, 0]))
    return output, info


def analysis(rows, links):
    tests = []
    for k in ('receiver', 'donor', 'pair'):
        tests.extend([('selected_bound', k + '_bound'), ('original', k + '_fixed')])
    for k in ('agreed', 'pooled_move', 'rule'):
        tests.extend([(k + '_chosen', v) for v in ('frozen', k + '_fair', k + '_reverse')])
    tests.extend([(k + s, 'frozen') for k in ('confirmed', 'pooled') for s in ('1', '2')])
    stats = aggregate(rows, tests, links)
    stats['pooled'] = {k: float(rows[k].sum()) for k in stats['means']}
    stats['flips'] = {k: [float(np.maximum(v - rows['frozen'], 0.).sum()),
                          float(np.maximum(rows['frozen'] - v, 0.).sum())]
                      for k, v in rows.items() if k in stats['means']}
    return stats


def main():
    check(not (RUN / 'report.json').exists(), 'Existing report')
    f = verified()
    check(digest(OUT / 'report.json') == REPORT, 'Primary drift')
    sel = json.loads((RUN / 'selection.json').read_text())
    check(config() == json.loads((RUN / 'lock.json').read_text()), 'Config drift')
    check(digest(RUN / 'lock.json') == sel['lock'], 'Lock drift')
    for name, sha in sel['files'].items():
        check(digest(RUN / name) == sha, 'Decision drift')
    rows, extra, info = [], [], []
    for rep in range(len(NEW)):
        for k in range(len(BLOCKS)):
            i = rep * len(BLOCKS) + k
            d = read(RUN / f'sign-{i}.npz')
            one, count = replay(f, d)
            one['split'] = np.full(len(one['ix']), rep * 3)
            more, usage = extras(f, d)
            check(np.array_equal(more['rule_chosen'], one['rule']), 'Policy drift')
            rows.append(one)
            extra.append(more)
            info.append(dict(**count, **usage))
        ix = np.concatenate([r['ix'] for r in rows[-len(BLOCKS):]])
        check(np.array_equal(np.sort(ix), np.arange(14987)), 'Coverage')
    panel = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    alt = {k: np.concatenate([r[k] for r in extra]) for k in extra[0]}
    base = {k: panel[k] for k in ('group', 'ix', 'split', 'frozen', 'selected_bound', 'original')}
    stats = summarize(panel, f['links'])
    more = analysis({**base, **alt}, f['links'])
    counts = {k: np.sum([r[k] for r in info], axis=0).tolist() for k in info[0]}
    path = RUN / 'panel.npz'
    check(not path.exists(), 'Existing panel')
    np.savez_compressed(path, **panel, **alt)
    bind(RUN / 'report.json', dict(stats=stats, extra=more, checks=decision(stats),
                                   exposure=counts, primary=evidence(f, OUT), repeat=evidence(f, RUN),
                                   selection=digest(RUN / 'selection.json'), files={path.name: digest(path)},
                                   code=digest(Path(__file__))))
    print(decision(stats))


if __name__ == '__main__':
    main()
