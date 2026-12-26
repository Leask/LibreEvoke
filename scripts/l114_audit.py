"""Post-hoc attribution on frozen predictions; never used to select a model."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_model import CUT
from l114_score import aggregate, allocate, normalize, read
from l114_train import SEEDS, config, parent
from l113_split import assignment, sides


def factor(q, u):
    """Separate the projection on q from an orthogonal change of direction."""
    scale = 1. + (u * q ** 2).sum(1, keepdims=True) / (q ** 2).sum(1, keepdims=True)
    return q * scale, q * (1. + u) / scale


def interventions(f, d, take):
    q = f['strength'].astype('d')
    sign, budget = d['sign'], d['budget']
    p = normalize(d['G'])
    change = allocate(p, sign, budget)
    scaled, direction = factor(q, change)
    large = np.where(q >= np.median(q, axis=1, keepdims=True), 1., -1.)
    fixed = np.empty_like(budget)
    for fold in range(5):
        other = (f['folds'] != fold) & d['eligible']
        fixed[f['folds'] == fold] = abs(d['target'][other]).sum(1).mean()
    row = f['row'][np.repeat(take, 2)]
    x = f['x'][np.repeat(take, 2)] / q[row]
    lex = f['alpha'] * f['lex'][take].ravel()

    def score(w):
        w = w.astype('f2').astype('d')
        check((w > 0.).all(), 'Missing posting')
        sides = np.einsum('ij,ij->i', w[row], x) + lex
        return (sides > 0.).reshape(-1, 2).all(1)

    def win(orientation, size, weights=p):
        return score(q * (1. + allocate(weights, orientation, size)))

    neg = -np.ones_like(q)
    quiet = abs(d['target']).sum(1) < CUT
    return dict(group=f['g'][take], ix=np.flatnonzero(take),
                base=score(q), student=score(q * (1. + change)),
                direct=score(q * (1. + d['direct'])),
                scaled=score(scaled), direction=score(direction),
                strength=win(sign, budget, q), fixed=win(sign, fixed),
                fixed_strength=win(sign, fixed, q), inverted=win(-sign, budget),
                down=win(neg, budget), up=win(-neg, budget),
                down_strength=win(neg, budget, q), up_strength=win(-neg, budget, q),
                sharpen=win(large, budget), flatten=win(-large, budget),
                silent=score(q * (1. + change * (~quiet)[:, None])),
                quiet=quiet[row].reshape(-1, 2).any(1),
                negative=(p * (sign < 0.)).sum(1)[row].reshape(-1, 2).mean(1))


def main():
    check(not (OUT / 'attribution.json').exists(), 'Already audited')
    report, fit = receipt('report'), receipt('fit')
    check(config() == receipt('lock') and digest(OUT / 'fit.json') == report['fit'], 'Fit')
    check(digest(OUT / 'fixed.npz') == fit['files']['results/fixed.npz'], 'Reference')
    f = read(OUT / 'fixed.npz')
    _, src, db, _, _ = parent()
    for k in ('ids', 'row', 'x', 'lex', 'e', 'strength', 'g'):
        check(np.array_equal(f[k], src[k]), k)
    stats, files = {}, {}
    parts = dict(original=[], expanded=[], extra=[])
    for i in range(3 * len(SEEDS)):
        path = OUT / f'{i}.npz'
        check(digest(path) == fit['files'][str(path)], 'Prediction drift')
        d = read(path)
        bucket = assignment(db['family'], SEEDS[i // 3])
        in_c = sides(f['e'], bucket) == i % 3
        check(not (d['which'] & ~in_c).any(), 'C drift')
        for name, use in zip(parts, (d['which'], in_c, in_c & ~d['which']), strict=True):
            rows = interventions(f, d, use)
            parts[name].append(dict(**rows, split=np.full(use.sum(), i)))
    controls = ('base', 'direct', 'down', 'up', 'direction', 'scaled', 'strength',
                'fixed', 'fixed_strength', 'flatten', 'sharpen', 'silent', 'down_strength')
    comp = [('student', k) for k in controls] + [(k, 'base') for k in controls[1:]]
    for name, chunks in parts.items():
        rows = {k: np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
        out = aggregate(rows, comp, f['links'])
        if name == 'original':
            ref = read(OUT / 'rank.npz')
            for k in ('base', 'ix', 'group', 'split', 'direct', 'student', 'strength'):
                key = {'student': 'student_G', 'strength': 'student_strength'}.get(k, k)
                check(np.array_equal(rows[k], ref[key]), 'Frozen score drift: ' + k)
        stats[name] = out
        path = OUT / ('audit-' + name + '.npz')
        check(not path.exists(), 'Existing audit')
        np.savez_compressed(path, **rows)
        files[name] = digest(path)
        print(name, out['means']['student'], out['means']['base'])
    bind(OUT / 'attribution.json', dict(code=digest(Path(__file__)), report=digest(OUT / 'report.json'),
                                        stats=stats, files=files))


if __name__ == '__main__':
    main()
