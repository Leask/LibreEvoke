"""Bind inherited candidate IDs, score caches and FIT-only margin probes."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l14_rank import view
from l14_teacher import REV
from l15_slates import DATA, OUT, panel, receipt
from l16_pool import external
from l17_gate import teacher as prior_teacher
from l17_train import config as previous_config
from l18_features import LIMIT, PAIRS, PREV, PRIOR, SHIFT
from l18_ridge import GAP, RIDGE, arms, columns, score, solve, standard
from l18_teacher import CHUNK

STATES = Path('states')
TRANSFER = 'c9f0327ca10108a1827262d292662beef2395b02791dfce44b16bb512c19291a'


def config():
    names = ['l1-8-signals.md', 'l18_teacher.py', 'l18_features.py', 'l18_ridge.py',
             'l18_train.py', 'l18_eval.py']
    files = {k: digest(Path(__file__).with_name(k)) for k in names}
    check(files['l18_teacher.py'] == receipt('teacher')['code'] and
          files['l18_features.py'] == receipt('features')['code'], 'Source drift')
    check(receipt('teacher')['revision'] == REV, 'Teacher')
    with chdir(PREV):
        check(previous_config() == receipt('lock')['config'], 'Previous lock')
        check(digest(OUT / 'audit.json') == PRIOR and receipt('teacher')['revision'] == REV,
              'L1.7 artifacts')
    with chdir(PAIRS):
        check(digest(OUT / 'teacher.json') == TRANSFER and receipt('teacher')['revision'] == REV,
              'L1.6 teacher')
    return dict(files=files, previous=PRIOR, transfer=TRANSFER, revision=REV,
                features=digest(OUT / 'features.json'), teacher=digest(OUT / 'teacher.json'),
                fit=LIMIT, gap=GAP, ridge=RIDGE)


def margins(name):
    if name == 'fit':
        with chdir(PREV):
            return prior_teacher().astype('d')
    if name == 'eval':
        info = receipt('teacher')
        check(digest(SHIFT / DATA / 'eval.npz') == info['panel'], 'Score binding')
        rows = []
        for start in range(0, info_size(name), CHUNK):
            path = DATA / f'eval-{start}.npy'
            check(digest(path) == info['files'][path.name]['sha'], 'Score drift')
            rows.append(np.load(path))
        return np.vstack(rows).astype('d')
    with chdir(PAIRS):
        path = DATA / f'{name}-teacher.npy'
        check(digest(path) == receipt('teacher')['files'][name]['sha'], 'Transfer drift')
        return np.load(path).astype('d')


def info_size(name):
    return receipt('features')['files'][name]['n']


def load(name):
    check(name == 'fit' or (OUT / 'lock.json').exists(), 'Freeze first')
    with chdir(PAIRS if name == 'trec' else SHIFT):
        ds = external() if name == 'trec' else panel(name)
    if name == 'fit':
        ds = {k: a[:LIMIT] for k, a in ds.items()}
    feat = DATA / f'{name}-features.npz'
    check(digest(feat) == receipt('features')['files'][name]['sha'], 'Features')
    with np.load(feat) as z:
        data = dict(z)
    check(np.array_equal(data['ids'], ds['ids']), 'Slate alignment')
    t = margins(name)
    check(np.isfinite(t).all() and t.shape == ds['ids'].shape, 'Score mismatch')
    data.update(x=view(ds, 'XA'), q=standard(t)[..., None])
    return ds, data, t


def fit():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Frozen')
    cfg = config()
    bind(OUT / 'config.json', cfg)
    ds, data, t = load('fit')
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.8 Evidence channels',
                     auto_connect_frameworks={'detect_repository': False,
                                              'pytorch': False, 'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    try:
        task.connect(cfg.copy())
        states, losses = {}, {}
        start = time.monotonic()
        for name, spec, kind in arms(True):
            x = columns(data, spec)
            state, risk = solve(x, ds['gains'], ds['judged'], ds['start'], t, kind)
            path = STATES / f'{name}.npz'
            check(not path.exists(), 'Existing model')
            np.savez(path, **state)
            states[name] = digest(path)
            losses[name + '-fit'] = [risk]
            check(abs(2 * score(x, state).var(1).mean() - GAP ** 2) < 1.e-9, 'Calibration')
            task.get_logger().report_scalar(name, 'fit', risk, iteration=0)
            print(name, x.shape[-1], round(risk, 6))
        bind(OUT / 'lock.json', dict(config=cfg, states=states, losses=losses,
                                     judged=int(ds['judged'].sum()),
                                     seconds=time.monotonic() - start))
    finally:
        task.close()


if __name__ == '__main__':
    fit()
