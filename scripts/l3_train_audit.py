"""Read-only NumPy witness for the first T2 training step."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


PINS = {
    'ta3103': 'f0f506bb03166623ff9e13d65adb2c484f4f142367b24cf4cdd8a234f08ec125',
    'tb3101': '5a1a347c68e71a794b53bf3979b0955a8d10d5b1231534b7cf4132e87e3aa9ee',
    'tc3101': 'a54d352f93e41cec8ab41a8bd313a596215e7434e9c2164ec82847f93b370194',
}
EPS = 1e-10


def require(ok):
    if not ok:
        raise ValueError('L3.1 witness mismatch')


def digest(path):
    require(path.resolve() == path and path.is_file())
    return sha256(path.read_bytes()).hexdigest()


def folder(base, run):
    pin = PINS[run]
    path = base / 'results' / run
    require(digest(path / 'receipt.json') == pin)
    require(json.loads((path / 'done.json').read_bytes()) == {'sha256': pin})
    status = json.loads((base / 'logs' / (run + '.exit.json')).read_bytes())
    require(status['code'] == 0 and not status['cause'] and not (path / 'failure.json').exists())
    require(digest(base / 'logs' / (run + '.log')) == status['log_sha256'])
    result = json.loads((path / 'receipt.json').read_bytes())['result']
    for name, pin in result['files'].items():
        if run != 'ta3103' or name in ('inputs.json', 'both.json'):
            require(digest(path / name) == pin)
    return path, result


def accuracy(a):
    return (a > 0).astype(float) + .5 * (a == 0)


def human(y, grades):
    # Enumerate the two permutations using independently normalized probabilities.
    x = np.exp(y - y.max(axis=1, keepdims=True))
    loss = 0.
    for i, j in combinations(range(4), 2):
        a, b, zero = x[:, i], x[:, j], x[:, 4]
        left = a / (a + b + zero) * b / (b + zero)
        right = b / (a + b + zero) * a / (a + zero)
        probability = left * (grades[:, i] >= grades[:, j]) + right * (grades[:, i] <= grades[:, j])
        loss -= np.log(probability).mean() / 6
    return loss


def check(actual, logged):
    require(abs(actual - logged) < EPS)


def audit(base):
    train, _ = folder(base, 'ta3103')
    feat, _ = folder(base, 'tb3101')
    fit, record = folder(base, 'tc3101')
    signs = np.array(json.loads((train / 'both.json').read_bytes())[:256])
    grades = np.stack([signs[:, 0], -signs[:, 0], signs[:, 1], -signs[:, 1]], axis=1)
    require(np.all(abs(grades) == 1))
    rows = np.arange(256)[:, None]
    win = np.nonzero(grades == 1)[1].reshape(-1, 2).repeat(2, axis=1)
    lose = np.tile(np.nonzero(grades == -1)[1].reshape(-1, 2), (1, 2))

    def diff(x):
        return x[rows, win] - x[rows, lose]

    blocks = []
    for name in ('block-0-32.npz', 'block-32-256.npz'):
        with np.load(feat / name, allow_pickle=False) as fd:
            blocks.append(dict(fd))
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    w = data['qw'].astype(float)
    h, e = data['vectors'].astype(float).transpose(1, 0, 2, 3)
    docs = np.zeros((256, 5, 64))
    for i in range(256):
        for j in range(5):
            _, u, v = np.intersect1d(data['qk'][i], data['dk'][i, j], return_indices=True)
            docs[i, j, u] = data['dw'][i, j, v]
    sem = np.einsum('ndk,nk->nd', docs, w)
    lex = data['lex']
    require(np.array_equal(lex, [x[1] for x in json.loads((train / 'inputs.json').read_bytes())[:256]]))
    temp = np.sqrt(sem.var(axis=1).mean())
    alpha = temp / np.sqrt(lex.var(axis=1).mean())
    check(temp, record['scale']['temperature'])
    check(alpha, record['scale']['alpha'])
    old = (sem + alpha * lex) / temp
    margin = diff(old)
    ref = dict(fine=accuracy(margin), coarse=accuracy(old[:, :4] - old[:, 4:]))
    for k, acc in ref.items():
        require(acc.mean() == record['baseline'][k]['rate'])
    check(human(old, grades), record['baseline']['true_loss'])

    mass = w.sum(axis=1)
    errors = margin < 0
    bounds = np.zeros_like(margin)
    flags = Counter(strict_errors=int(errors.sum()), ties=int((margin == 0).sum()))
    for i, j in zip(*errors.nonzero(), strict=True):
        x = docs[i, win[i, j]] - docs[i, lose[i, j]]
        linear = w[i] * (x - (x @ w[i]) / mass[i])
        mat = (e[i].T * linear) @ h[i]
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        spectral = .25 * s.sum()
        box = .25 * np.abs(linear).sum()
        simplex = mass[i] * x.max() - x @ w[i]
        require(-EPS <= spectral <= box + EPS and box <= simplex + EPS)
        move = (h[i] @ (.25 * (u @ vh)).T * e[i]).sum(axis=1)
        check(spectral, move @ linear)
        bounds[i, j] = spectral / temp
        for key, delta in [('spectral', spectral), ('box', box), ('simplex', simplex)]:
            limit = margin[i, j] + delta / temp
            flags[key] += int(limit > EPS)
            flags[key + '_boundary'] += int(abs(limit) <= EPS)
        flags['sae_correct'] += int(diff(sem)[i, j] > 0)
        flags['lexical_correct'] += int(diff(lex)[i, j] > 0)

    project = {}
    for name, entry in record['fits'].items():
        z = np.load(fit / (name + '.npy'), allow_pickle=False)
        check(np.linalg.norm(z, ord=2), entry['norm'])
        delta = np.einsum('nki,nki->nk', e @ z, h)
        v = w * (1. + delta - ((w * delta).sum(1) / mass)[:, None])
        require(np.array_equal(w > 0, v > 0))
        require(np.max(abs(v.sum(1) - mass)) < EPS)
        check(np.sqrt(np.mean(((v - w) ** 2).sum(1) / (w ** 2).sum(1))), entry['drift_rms'])
        scores = (np.einsum('ndk,nk->nd', docs, v) + alpha * lex) / temp
        check(human(scores, grades), entry['true_loss'])
        current = diff(scores)
        require(np.all((current - margin)[errors] <= bounds[errors] + EPS))
        project[name] = current
        for key, val in [('fine', current), ('coarse', scores[:, :4] - scores[:, 4:])]:
            acc = accuracy(val)
            change = acc - ref[key]
            require(entry[key] == dict(rate=acc.mean(), gain=change.clip(min=0).sum(),
                                       harm=-change.clip(max=0).sum()))

    by_group = {}
    for label, subset in [('open', margin + bounds > EPS), ('other', margin + bounds <= EPS)]:
        keep = errors & subset
        samples = []
        for seed in (31011, 31013, 31019):
            a, b = (project[f'{seed}-1-{name}'][keep] for name in ('both', 'blind'))
            dx = a - b
            samples.append(dict(seed=seed, improved=int((dx > EPS).sum()), worse=int((dx < -EPS).sum()),
                                unchanged=int((abs(dx) <= EPS).sum()), both=int((a > 0).sum()),
                                blind=int((b > 0).sum()), mean=float(dx.mean()) if len(dx) else None))
        by_group[label] = dict(count=int(keep.sum()), seeds=samples)
    return dict(parents=PINS, numpy=np.__version__, fits=len(project),
                opportunity=dict(flags), details=by_group)
