"""Separate direction scarcity, observed flips, abstention and dose."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l114_score import aggregate, read
from l117_null import expected, placebos, strata
from l117_score import verified
from l117_witness import ARMS, BLOCKS, NEW, RUN, config


def audit(f, ix, move):
    up, down, size, state = move.T
    state = state.astype(int)
    where = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][where]
    q = f['q']
    x = f['x'][where] / q[row]
    lex = f['alpha'] * f['lex'][ix].ravel()
    i = np.arange(len(q))
    hits = []
    for k in (0, 1, 2, -2, -1):
        w = q.copy()
        w[i, up.astype(int)] += size * k / 2
        w[i, down.astype(int)] -= size * k / 2
        check(np.array_equal(w, w.astype('f2')), 'FP16 drift')
        hits.append(np.einsum('ij,ij->i', w[row], x) + lex > 0.)
    hits = np.column_stack(hits)
    eligible = state >= 2
    step = np.maximum(state - 3, 0)
    active = step > 0
    widths = dict(rule=step, frozen=step * 0, full=2 * eligible, half=eligible.astype(int),
                  gate_full=2 * active, gate_half=active.astype(int), reverse=-step,
                  rejected_back=-((state > 0) & ~active).astype(int))
    for j, name in enumerate(('absent', 'quiet', 'veto'), 1):
        widths[name + '_half'] = (state == j).astype(int)
        widths[name + '_full'] = 2 * (state == j)

    def dual(v):
        return v.reshape(-1, 2).all(1).astype(float)

    win = {k: dual(hits[np.arange(len(row)), v[row]]) for k, v in widths.items()}
    choices = hits.copy()
    choices[~eligible[row]] = choices[~eligible[row], :1]
    win['forward_bound'] = dual(choices[:, :3].any(1))
    win['signed_bound'] = dual(choices.any(1))
    controls = placebos(hits[:, :3], row, size, eligible, step)
    code = strata(row, size, state.clip(max=3))
    controls['observed'] = expected(hits[:, :3], row, code, step)
    info = dict(exposure=np.bincount(state[row], minlength=6),
                mass=float((step[row] * size[row]).sum()) / 2.)
    for key, (prob, mixed) in controls.items():
        win[key] = prob
        info['mixed_' + key] = mixed
    return dict(group=f['g'][ix], ix=ix, **win), info


def summarize(rows, links):
    tests = [('rule', k) for k in ('frozen', 'joint', 'observed', 'dose', 'reverse',
                                   'gate_full', 'gate_half', 'half', 'full')]
    tests.extend([('gate_full', 'gate'), ('gate_half', 'half_gate')])
    tests.extend((k, 'frozen') for k in rows if k.endswith(('_bound', '_back', '_full', '_half')))
    stats = aggregate(rows, tests, links)
    stats['pooled'] = {k: float(rows[k].sum()) for k in stats['means']}
    stats['flips'] = {k: [float(np.maximum(rows[k] - rows['frozen'], 0.).sum()),
                          float(np.maximum(rows['frozen'] - rows[k], 0.).sum())]
                      for k in stats['means']}
    return stats


def main():
    check(not (RUN / 'report.json').exists(), 'Already scored')
    f = verified()
    selection = json.loads((RUN / 'selection.json').read_text())
    check(config() == json.loads((RUN / 'lock.json').read_text()), 'Config drift')
    check(digest(RUN / 'lock.json') == selection['lock'], 'Lock drift')
    for k, sha in selection['files'].items():
        check(digest(RUN / k) == sha, 'Action drift')
    out, files, rules = {}, {}, {}
    for j, arm in enumerate(ARMS):
        data, info = [], []
        for rep in range(len(NEW)):
            for k in range(len(BLOCKS)):
                path = RUN / f'witness-{rep * len(BLOCKS) + k}.npz'
                d = read(path)
                row, counts = audit(f, d['ix'], d['moves'][j])
                row['split'] = np.full(len(row['ix']), rep * 3)
                data.append(row)
                info.append(counts)
            ix = np.concatenate([v['ix'] for v in data[-len(BLOCKS):]])
            check(np.array_equal(np.sort(ix), np.arange(14987)), 'Incomplete B')
        rows = {k: np.concatenate([v[k] for v in data]) for k in data[0]}
        if not j:
            rules.update({k: rows[k] for k in ('ix', 'group', 'split')})
        check(np.array_equal(rows['ix'], rules['ix']), 'Different assignment')
        rules[arm] = rows['rule']
        path = RUN / (arm + '.npz')
        check(not path.exists(), 'Existing panel')
        np.savez_compressed(path, **rows)
        files[path.name] = digest(path)
        counts = {k: np.sum([item[k] for item in info], axis=0).tolist() for k in info[0]}
        stats = summarize(rows, f['links'])
        out[arm] = dict(stats=stats, exposure=counts)
        print(arm, stats['comparisons']['rule:joint'])
    comparisons = [(ARMS[1], ARMS[0]), (ARMS[2], ARMS[0]), (ARMS[2], ARMS[1])]
    paired = aggregate(rules, comparisons, f['links'])
    bind(RUN / 'report.json', dict(results=out, paired=paired, files=files,
                                   selection=digest(RUN / 'selection.json'), code=digest(Path(__file__))))


if __name__ == '__main__':
    main()
