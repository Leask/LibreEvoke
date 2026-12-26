"""Fit matched corrections without opening the external relevance labels."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import SEEDS
from l14_rank import dataset
from l15_scale import rms
from l15_slates import OLD, OUT, panel, receipt
from l15_train import identity
from l16_pairs import ARMS, I, J, design, forward, inputs, network, pair_delta, shuffle, support

PREV = Path('../shift-v15')
STATES = Path('states')
OLD_LOCK = 'd590ec244998373e21664b6bd6f320dd1f0789df933c2c8746d9810aa38c402a'


def config():
    names = ['l1-6-pairs.md', 'l16_trec.py', 'l16_pool.py', 'l16_pairs.py',
             'l16_train.py', 'l16_eval.py']
    files = {name: digest(Path(__file__).with_name(name)) for name in names}
    check(files['l16_trec.py'] == receipt('trec')['code'] and
          files['l16_pool.py'] == receipt('encoding')['code'], 'Pool source')
    check(digest(OUT / 'trec.json') == receipt('encoding')['data'], 'TREC inputs')
    with chdir(PREV):
        check(digest(OUT / 'lock.json') == OLD_LOCK and identity() == receipt('lock')['config'],
              'L1.5 binding')
        scales = receipt('scale')
        check(scales['audit'] == digest(OUT / 'audit.json'), 'Old scale')
    return dict(files=files, previous=OLD_LOCK, pool=digest(OUT / 'pool.json'),
                trec=digest(OUT / 'trec.json'), rms=scales['rms']['XA-P'],
                arms=list(ARMS), seeds=list(SEEDS), batch=128, epochs=6, lr=.002)


def training_data():
    with chdir(OLD):
        given = dataset('fit')
        given['judged'] = given['ids'] >= 0
    with chdir(PREV):
        panels = [given, panel('fit'), panel('wands')]
    designs = [design(ds) for ds in panels]
    stats = [support(d) for d in designs]
    check([s['n'] for s in stats[:2]] == [3100, 1173] and stats[2]['n'] > 0, 'FIT support')
    keys = ('x', 't', 'xtra', 'a', 'start', 'ids')
    train = {k: np.concatenate([s[k][d['eligible']] for s, d in zip(panels, designs)])
             for k in keys}
    for k in ('matches', 'regular', 'sign', 'cell'):
        train[k] = np.concatenate([d[k][d['eligible']] for d in designs])
    return train, panels[1], stats


def schedule(rng, main, extra, mix):
    order = rng.permutation(main)
    if mix:
        order[4::5] = rng.integers(main, main + extra, len(order[4::5]))
    return order


def fit(train, main, arm, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = train['sign'] if arm != 'N' else shuffle(train['sign'], train['cell'], seed)
    w = train['regular' if arm == 'U' else 'matches']
    x = torch.from_numpy(inputs(train, arm)).cuda()
    valid = torch.from_numpy(train['ids'] >= 0).cuda()
    labels, weights = [torch.as_tensor(t, device='cuda', dtype=torch.float32) for t in (y, w)]
    i, j = [torch.as_tensor(t, device='cuda') for t in (I, J)]
    model = network(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    trace = []
    for _ in range(6):
        perm = schedule(rng, main, len(x) - main, arm == 'W')
        steps = []
        for start in range(0, main, 128):
            ix = torch.as_tensor(perm[start:start + 128], device='cuda')
            edge, r = forward(model, x[ix], valid[ix], arm)
            logits = (edge if arm == 'M' else pair_delta(r))[:, i, j]
            loss = (F.softplus(-labels[ix] * logits) * weights[ix]).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps.append(loss.detach())
        trace.append(torch.stack(steps).mean().item())
    check(np.isfinite(trace).all(), 'Training failure')
    return model.eval().cpu(), trace


@torch.inference_mode()
def predict(model, ds, arm):
    x = torch.from_numpy(inputs(ds, arm))
    valid = torch.from_numpy(ds['ids'] >= 0)
    edge, r = forward(model, x, valid, arm)
    return edge.numpy()[:, I, J].astype('d'), r.numpy().astype('d')


def train():
    from clearml import Task

    torch.set_num_threads(1)
    idle()
    check(not (OUT / 'lock.json').exists(), 'Results frozen')
    cfg = config()
    bind(OUT / 'config.json', cfg)
    data, calibration, stats = training_data()
    print('support', stats)
    main = stats[0]['n'] + stats[1]['n']
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.6 Matched Pairs',
                     auto_connect_frameworks={'detect_repository': False,
                                              'pytorch': False, 'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    try:
        task.connect(cfg.copy())
        start = time.monotonic()
        states, losses, factors = {}, {}, {}
        for arm in ARMS:
            for i, seed in enumerate(SEEDS):
                key = f'{arm}-{seed}'
                path = STATES / (key + '.pt')
                check(not path.exists(), 'Existing state')
                model, trace = fit(data, main, arm, seed)
                torch.save(model.state_dict(), path)
                states[key] = digest(path)
                losses[key] = trace
                amplitude = rms(predict(model, calibration, arm)[1])
                check(np.isfinite(amplitude) and amplitude > 1.e-8, 'Degenerate corrections')
                factors[key] = cfg['rms'][i] / amplitude
                for epoch, value in enumerate(trace):
                    task.get_logger().report_scalar(arm, str(seed), value, iteration=epoch)
                print(key, round(trace[-1], 5), round(amplitude, 4))
        bind(OUT / 'lock.json', dict(config=cfg, support=stats, states=states, losses=losses,
                                    factors=factors, seconds=time.monotonic() - start,
                                    peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        task.close()


if __name__ == '__main__':
    train()
