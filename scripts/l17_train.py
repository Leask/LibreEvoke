"""Train and freeze L1.7 on retrieved FIT. No evaluation judgments."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import SEEDS
from l14_rank import view
from l15_scale import rms
from l15_slates import OUT, panel, receipt
from l16_train import config as previous_config
from l17_gate import calibrate, teacher
from l17_teacher import SHIFT
from l17_utility import (I, J, center, expected, incident, network, normalize,
                         point_loss, projection, sensitivity)

STATES = Path('states')
PAIRS = Path('../pairs-v16')
LOCK = '4a5d3afea963a8e8dabb52ca19b8700d516678673994cfce1a9697ee7b214f79'
AUDIT = 'c61486574270bf4e499a0da4e55f82e6b631be17d65229a09c15cc7b3f28e2ae'


def config():
    names = ['l1-7-utility.md', 'l17_utility.py', 'l17_train.py', 'l17_eval.py',
             'l17_gate.py', 'l17_teacher.py']
    files = {k: digest(Path(__file__).with_name(k)) for k in names}
    check(receipt('teacher')['code'] == files['l17_teacher.py'], 'Teacher code')
    with chdir(PAIRS):
        cfg = previous_config()
        check(digest(OUT / 'lock.json') == LOCK and cfg == receipt('lock')['config'],
              'Previous lock')
        for key in ('l16_review', 'l16_teacher'):
            files[key + '.py'] = digest(Path('code') / (key + '.py'))
    return dict(files=files, previous=LOCK, rms=cfg['rms'], teacher=digest(OUT / 'teacher.json'),
                seeds=list(SEEDS), batch=128, epochs=6, lr=.002)


def point_weights(mask, edges):
    weight = incident(edges) * mask
    # A singleton always has unit normalized mass, even if its PDF underflows.
    only = mask.sum(1) == 1
    weight[only] = mask[only]
    return normalize(weight)


def training_data():
    with chdir(SHIFT):
        ds = panel('fit')
    x = view(ds, 'XA').astype('f')
    b = ds['start'].astype('d')
    check(np.isfinite(x).all() and np.isfinite(b).all() and
          (ds['ids'] >= 0).all() and np.all(np.diff(b) < 1.e-6), 'FIT mismatch')
    aux, stats = calibrate(ds, teacher())
    # Use FP64 for the tail of the Gaussian.
    idle()
    edges = np.concatenate([sensitivity(torch.from_numpy(v).cuda()).cpu().numpy()
                            for v in np.array_split(b, 32)])
    mask = ds['judged']
    uniform = normalize(mask)
    local = point_weights(mask, edges)
    check(np.allclose(uniform.sum(1), local.sum(1)), 'Zero local mass')
    active = mask.any(1)
    stats.update(queries_with_labels=int(active.sum()), labels=int(mask.sum()),
                 mean_l1=float(abs(uniform - local).sum(1)[active].mean()))
    data = dict(x=x, y=ds['gains'], local=local, uniform=uniform)
    for name, w in aux.items():
        data[name] = np.pad(w, ((0, len(x) - len(w)), (0, 0)))
    tensors = {k: torch.as_tensor(v, device='cuda', dtype=torch.float32) for k, v in data.items()}
    return tensors, (x, b), stats, ('S', 'O', 'GS', 'GO', *aux)


def fit(data, arm, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(data['x'].shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    i, j = [torch.as_tensor(v, device='cuda') for v in (I, J)]
    weights = data['uniform' if arm in ('S', 'O') else 'local']
    aux = data.get(arm)
    trace = []
    for _ in range(6):
        steps = []
        perm = torch.as_tensor(rng.permutation(len(weights)), device='cuda')
        for ix in perm.split(128):
            pred = model(data['x'][ix])
            cost = point_loss(pred, data['y'][ix], arm not in ('S', 'GS'))
            loss = (weights[ix] * cost).sum(1).mean()
            if aux is not None:
                m = torch.logit(expected(pred), eps=1.e-6)
                w = aux[ix]
                pair = F.softplus(-w.sign() * (m[:, i] - m[:, j]))
                loss = loss + .25 * (w.abs() * pair).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps.append(loss.detach())
        trace.append(torch.stack(steps).mean().item())
    check(np.isfinite(trace).all(), 'Training failure')
    return model.eval().cpu(), trace


@torch.inference_mode()
def predict(model, x):
    return center(expected(model(torch.from_numpy(x))).numpy().astype('d'))


def train():
    from clearml import Task

    torch.set_num_threads(1)
    idle()
    check(not (OUT / 'lock.json').exists(), 'Results frozen')
    cfg = config()
    bind(OUT / 'config.json', cfg)
    data, (x, b), stats, arms = training_data()
    print('support', stats)
    torch.backends.cuda.matmul.allow_tf32 = False
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.7 Exchange utility',
                     auto_connect_frameworks={'detect_repository': False,
                                              'pytorch': False, 'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    try:
        task.connect(cfg.copy())
        start = time.monotonic()
        states, losses, factors, slopes = {}, {}, {}, {}
        for arm in arms:
            for i, seed in enumerate(SEEDS):
                key = f'{arm}-{seed}'
                path = STATES / (key + '.pt')
                check(not path.exists(), 'Existing state')
                model, trace = fit(data, arm, seed)
                torch.save(model.state_dict(), path)
                states[key] = digest(path)
                losses[key] = trace
                m = predict(model, x)
                amplitude = rms(m)
                check(np.isfinite(amplitude) and amplitude > 1.e-8, 'Degenerate corrections')
                factors[key] = cfg['rms'][i] / amplitude
                if arm == 'GO':
                    slopes[key] = projection(m, b)
                    factors[f'GO-X-{seed}'] = cfg['rms'][i] / rms(m - slopes[key] * center(b))
                for epoch, value in enumerate(trace):
                    task.get_logger().report_scalar(arm, str(seed), value, iteration=epoch)
                print(key, round(trace[-1], 5), round(amplitude, 4))
        bind(OUT / 'lock.json', dict(config=cfg, support=stats, states=states, losses=losses,
                                    slopes=slopes, arms=list(arms), factors=factors,
                                    seconds=time.monotonic() - start,
                                    peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        task.close()


if __name__ == '__main__':
    train()
