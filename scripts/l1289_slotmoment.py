"""Fit signed and sign-invariant query priorities without a sampled menu."""

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, hybrid, rank
from l1276_jointfloor import basis
from l1287_pickmotion import FIELDS as TEACHER_FIELDS
from l1288_motionpower import ARMS, EPS, POLICIES, RIDGE

SEED = 128901
STEPS = 4
TEACHER_ARMS = ('hh', 'hb', 'bh', 'bb', 'anti_hh', 'anti_bb', 'fair', 'raw', 'reflect', 'base')


def orient(step, score):
    flip = (step * score).sum(-1, keepdims=True) < 0.
    return np.where(flip, -step, step)


def validate_teacher(data, axes, moves, old):
    values = []
    ties = np.zeros(2, dtype=int)
    for r, (docs, grade) in enumerate(lists(data)):
        w = data['qw'][r].astype(float)
        raw = data['step'][r]
        for side in (0, 1):
            h, b = moves[r, side]
            signs = axes[r, side]
            a, c = np.where(signs.any(1, keepdims=True), signs, w)
            ties += np.array([(h * c).sum() == 0., (b * a).sum() == 0.], dtype=int)
            steps = np.stack([h, orient(h, c), orient(b, a), b, -h, -b, h, raw, -raw, raw * 0.])
            check((abs(steps[:-1]).sum(1) == abs(raw).sum()).all(), 'Equal cost')
            check(not steps.sum(1).any() and (abs(steps) <= .25 * w).all(), 'Capacity')
            after = w + steps
            check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Grid')
            s = docs @ after.T
            v = np.column_stack([metrics(s[i::2], grade[i::2]) for i in (side, 1 - side)])
            v[6] = .5 * (v[0] + v[4])
            ref = old[r, side, [0, 7, 8, 9, 10, 11]]
            check(np.allclose(v[[0, 3, 4, 7, 8, 9]], ref, rtol=0., atol=EPS), 'Teacher replay')
            values.append(v)
    values = np.asarray(values).reshape(len(moves), 2, -1, 4)
    rows = (values - values[:, :, -1:]).mean(1)
    learned = {k: dict(zip(TEACHER_FIELDS, v.tolist(), strict=True))
               for k, v in zip(TEACHER_ARMS, rows.mean(0), strict=True)}
    hh, hb, bh, bb = rows[:, :4, 2:].transpose(1, 0, 2)
    factors = .5 * np.stack([(hh - bh) + (hb - bb), (hh - hb) + (bh - bb)], axis=1)
    diff = np.concatenate([factors[:, :1], rows[:, :1, 2:] - rows[:, 2:, 2:]], axis=1)
    test = screen(diff)
    info = dict(learned=learned, factors=factors.mean(0).tolist(), ties=ties.tolist(),
                screen=test, gate=test['passed'])
    return info, values


def normalize(y, axis):
    u = y - y.mean(axis, keepdims=True)
    rms = np.sqrt(np.square(u).mean(axis, keepdims=True))
    return u / np.where(rms > EPS, rms, 1.), np.squeeze(rms > EPS, axis=axis)


def design(rows, bank):
    w = rows['qw'].astype(float)
    x = np.concatenate([basis(rows['qi'], w, bank), w[:, :, None]], axis=-1)
    return normalize(x, 1)[0]


def fit(x, y, ok):
    check(ok.any(), 'Missing votes')
    d = x.shape[-1]
    g = x.transpose(0, 2, 1) @ x / x.shape[1]
    u = np.einsum('qij,qhi->qhj', x, y) / x.shape[1]
    weight = ok.sum(1) / ok.sum()
    first = np.einsum('qij,q->ij', g, weight)
    second = np.einsum('qij,qkl,q->ikjl', g, g, weight, optimize=True).reshape(d * d, -1)
    second += RIDGE * np.eye(d * d)
    target = u[ok]
    rhs = target.T @ target / len(target)
    signed = np.linalg.solve(first + RIDGE * np.eye(d), target.mean(0))
    raw = np.linalg.solve(second, rhs.ravel()).reshape(d, d)
    residual = np.einsum('qij,q->ij', g @ raw @ g, weight) + RIDGE * raw - rhs
    check(abs(residual).max() < 1.e-9, 'Second moment fit')
    check(abs(first @ signed + RIDGE * signed - target.mean(0)).max() < 1.e-9, 'First moment fit')
    spectrum, vectors = np.linalg.eigh(.5 * (raw + raw.T))
    power = (vectors * spectrum.clip(min=0.)) @ vectors.T
    return signed, power, spectrum


def learn(x, axes, site):
    y, active = normalize(axes, -1)
    rng = np.random.default_rng(SEED + site)
    perm = rng.permuted(np.tile(np.arange(x.shape[1]), (len(x), 1)), axis=1)
    human = fit(x, y[:, :, 0], active[:, :, 0])
    native = fit(x, y[:, :, 1], active[:, :, 1])
    shuffled = np.take_along_axis(y[:, :, 0], perm[:, None], axis=2)
    null = fit(x, shuffled, active[:, :, 0])
    signed, power, eig = map(np.stack, zip(human, native, null, strict=True))
    return dict(signed=signed, power=power, spectrum=eig, perm=perm.astype(np.int32))


def project(x, a, step):
    u = np.einsum('qij,qi->qj', x, step)
    return np.einsum('qij,qj->qi', x, u @ a)


def refine(ids, w, x, signed, a):
    def take(signal):
        return grid(ids, w, signal[:, :, None])(np.ones(1))

    step = take(signed)
    changed = []
    for _ in range(STEPS):
        direction = project(x, a, step)
        proposal = take(direction)
        old = (step * direction).sum(1)
        new = (proposal * project(x, a, proposal)).sum(1)
        accept = new > old + 1.e-12 * np.maximum(1., abs(old))
        step = np.where(accept[:, None], proposal, step)
        changed.append(accept)
    return orient(step, signed), np.stack(changed, axis=1)


def policy(rows, x, params):
    ids, w = rows['qi'], rows['qw'].astype(float)
    h, b = [np.einsum('qij,j->qi', x, v) for v in params['signed'][:2]]
    a, c, shuffle = params['power']
    rank_one = np.outer(params['signed'][0], params['signed'][0])
    arms = [(h, a), (h, rank_one), (h, c), (h, shuffle), (b, c)]
    out, trace = {}, []
    for k, (v, m) in zip(POLICIES, arms, strict=True):
        out[k], passed = refine(ids, w, x, v, m)
        trace.append(passed)
    raw = grid(ids, w, w[:, :, None])(np.ones(1))
    out.update(raw=raw, reflect=-raw, base=np.zeros_like(raw), reverse=-out['power'])
    for k, delta in out.items():
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
        check(not delta.sum(1).any() and (abs(delta) <= .25 * w).all(), 'Cap')
        if k != 'base':
            check((abs(delta).sum(1) == abs(raw).sum(1)).all(), 'Cost')
    check(not trace[1].any(), 'Rank-one linear optimum')
    return out, np.stack(trace, axis=1)


def capture(steps, axes):
    y, ok = normalize(axes[:, :, 0], -1)
    delta = steps[:, :len(POLICIES)]
    mass = np.abs(delta).sum(2)
    utility = np.einsum('qki,qhi->qhk', delta, y) / mass[:, None]
    same = (abs(delta) == abs(delta[:, 1:2])).all(-1)
    return dict(halves=int(ok.sum()), moved=(~same).sum(0).tolist(),
                energy=np.square(utility[ok]).mean(0).tolist(), signed=utility[ok].mean(0).tolist())


def evaluate(data, probes, mixture, bank, x, params):
    moves, signals = policy(data, x, params)
    other = design(probes, bank)
    control, probe = policy(probes, other, params)
    for rows, original in ((data, moves), (probes, control)):
        one = {k: rows[k][:1] for k in ('qi', 'qw')}
        solo = policy(one, design(one, bank), params)[0]
        check(all(np.array_equal(solo[k], v[:1]) for k, v in original.items()), 'Singleton')
    layout = dict(zip(SLOTS, ARMS, strict=True))
    old, values, steps = rank(data, {k: moves[v] for k, v in layout.items()})
    learned = {v: old[k] for k, v in layout.items()}
    diff = hybrid(data, steps, mixture)
    summary = diff.mean(0).transpose(1, 0, 2).reshape(len(ARMS), 4)
    stats, saved = score(probes, control)
    for t, k in enumerate(ARMS):
        learned[k].update({key: stats[k][key] for key in FIELDS[2:5]})
        learned[k].update(dict(zip(FIELDS[5:], summary[t].tolist(), strict=True)))
    margins = np.stack([saved['margin_' + k] for k in ('power', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['power'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['power']
    gate = {f: all(main[f] > learned[k][f] + 1.e-12 for k in (*ARMS[1:], 'fair'))
            for f in (*FIELDS[2:4], *FIELDS[5:])}
    gate['private'] = main['private'] >= max(learned[k]['private'] for k in ('base', 'raw'))
    gate['pure'] = all(main[f] >= learned['base'][f] for f in FIELDS[:2])
    tests = []
    for cell in diff.transpose(1, 0, 2, 3):
        fair = .5 * (cell[:, :1] + cell[:, -1:])
        tests.append(screen(cell[:, :1] - np.concatenate([cell[:, 1:], fair], axis=1)))
    gate['screen'] = all(t['passed'] for t in tests)
    return learned, gate, tests, dict(signals=signals, probe=probe, steps=steps, values=values, diff=diff, **saved)
