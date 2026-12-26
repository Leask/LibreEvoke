"""L1.14: save out-of-fold predictions before testing reversed rankings."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l112_data import device
from l113_run import linkage, setup
from l113_split import assignment, covered, sides
from l113_teacher import broad, load, solve
from l114_model import ARMS, CUT, LR, STEPS, corpus, groups, learn, packs

LOCK = 'e569ea45da1b8bbf275261416bd438270ac04f7e86e5e5a44235d6934514381a'
SEEDS = list(range(11420, 11424))


def config():
    files = ('l1-14-share.md', 'l114_model.py', 'l114_train.py')
    return dict(parent=LOCK, files={k: digest(Path(__file__).with_name(k)) for k in files},
                steps=STEPS, lr=LR, seeds=SEEDS, arms=list(ARMS), cut=CUT)


def parent():
    with chdir('../consensus-v113'):
        check(digest(OUT / 'lock.json') == LOCK and setup() == receipt('lock'), 'Inputs')
        return load()


def atom_mean(ids, u, use):
    """Shrink to a uniform prior with the weight of five observations."""
    pos = ids[use].ravel()
    share = abs(u[use]) / abs(u[use]).sum(1, keepdims=True)
    n = ids.max() + 1
    total = np.bincount(pos, weights=share.ravel(), minlength=n)
    count = np.bincount(pos, minlength=n)
    return (total + 5. / ids.shape[1]) / (count + 5.)


def split(fit, db, bucket, c):
    p, e = db['pairs'], fit['e']
    bins = sides(p, bucket)
    which = covered(e, sides(e, bucket), p[:, 0], bins, c)
    use = (bins >= 0) & (bins != c)
    eligible = np.ones(len(fit['ids']), bool)
    for i in range(3):
        if i != c:
            eligible &= np.isin(fit['ids'], p[bins == i, 0])
    check((bucket[p[use, 1:]] != c).all(), 'Teacher saw C')
    check((bucket[e[which, 2:]] == c).all(), 'Scoring outside C')
    check(eligible[fit['row'][np.repeat(which, 2)]].all(), 'Coverage')
    return which, use, eligible


def crossfit(fit, bank, target, eligible, index):
    group, folds = groups(fit)
    estimates, states, curves = {}, {}, {}
    for fold in range(5):
        test = folds == fold
        train = eligible & ~test
        active = train & (abs(target).sum(1) >= CUT)
        prior = atom_mean(fit['atoms'], target, active)
        estimates.setdefault('prior', np.zeros_like(target))[test] = prior[fit['atoms'][test]]
        seed = 114000 + index * 5 + fold
        for k in ARMS:
            pred, state, trace = learn(bank[k], target, group, train, test, k == 'G', seed)
            states[f'{k}{fold}'] = state
            for key, values in pred.items():
                tag = k if key == 'share' else key
                arr = np.zeros((len(test), *values.shape[1:]))
                estimates.setdefault(tag, arr)[test] = values
            for key, values in trace.items():
                tag = k if key == 'share' else key
                curves.setdefault(tag, []).append(values)
    return estimates, states, {k: np.mean(v, axis=0) for k, v in curves.items()}


def train(index, fit, db, docs, linear, bank, bucket, single):
    c = index % 3
    which, use, eligible = split(fit, db, bucket, c)
    target, err = solve(linear, use, len(eligible))
    extra, sd = corpus(fit, docs, bucket != c)
    bank['R'] = torch.cat((bank['G'], device(extra, 'cuda')), 2)
    pred, states, traces = crossfit(fit, bank, target, eligible, index)
    weights = Path('states') / f'{index}.pt'
    path = OUT / f'{index}.npz'
    check(not weights.exists() and not path.exists(), 'Existing predictions')
    torch.save(states, weights)
    np.savez_compressed(path, **pred, target=target, sd=sd, eligible=eligible,
                        a=single[(c + 1) % 3], b=single[(c + 2) % 3], which=which)
    return {str(k): digest(k) for k in (weights, path)}, err, traces


def main():
    from clearml import Task

    torch.set_num_threads(2)
    idle()
    check(not (OUT / 'lock.json').exists(), 'Existing attempt')
    src, fit, db, docs, lex = parent()
    group, folds = groups(fit)
    check(len(np.unique(group)) == 511, 'FIT drift')
    idle()
    bind(OUT / 'lock.json', config())
    linear = broad(src, fit, db['pairs'], docs, lex, 'cuda')
    bank = packs(fit, src[-1].cuda())
    data = OUT / 'fixed.npz'
    keep = ('e', 'g', 'row', 'x', 'alpha', 'lex', 'sem', 'strength', 'origins', 'ids')
    np.savez_compressed(data, **{k: fit[k] for k in keep}, group=group, folds=folds,
                        links=linkage(db))
    files = {str(data): digest(data)}
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.14 Relative atom mass',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    metrics, residuals = {}, []
    start = time.monotonic()
    try:
        task.connect(config())
        for rep, seed in enumerate(SEEDS):
            bucket = assignment(db['family'], seed)
            bins = sides(db['pairs'], bucket)
            single = []
            for c in range(3):
                u, err = solve(linear, bins == c, len(group))
                residuals.append(err)
                single.append(u)
            for c in range(3):
                i = rep * 3 + c
                out, err, curves = train(i, fit, db, docs, linear, bank, bucket, single)
                files.update(out)
                residuals.append(err)
                for k, curve in curves.items():
                    key = f'split{i}'
                    metrics[k + '-' + key] = curve.tolist()
                    for step, val in enumerate(curve):
                        task.get_logger().report_scalar(k, key, float(val), iteration=step)
                print(i + 1, 'of 12', round(time.monotonic() - start, 1), 'seconds')
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    bind(OUT / 'fit.json', dict(lock=digest(OUT / 'lock.json'), files=files,
                                trace=trace, residual=max(residuals), losses=metrics,
                                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                                seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
