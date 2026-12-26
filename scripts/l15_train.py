"""L1.5: masked ranking and a score-gap anchor on unjudged competition."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import D, SEEDS
from l13_train import BATCH, net, pair_weights, preferences
from l14_rank import verify_training, view
from l15_slates import OLD, OUT, panel, receipt

ARMS = ('S-R', 'XA-R', 'XA-P')


def targets(ds):
    known = ds['judged']
    both = known[:, :, None] & known[:, None, :]
    valid = ds['ids'] >= 0
    present = valid[:, :, None] & valid[:, None, :]
    weights = pair_weights(ds['gains'], ds['ideal']) * both * present
    # Normalize by unknown-pair discount mass, not by the number of labels.
    prior = np.triu(abs(D[:, None] - D), 1) * (present & ~both)
    total = weights.sum((1, 2), keepdims=True)
    prior *= .5 * total / np.maximum(prior.sum((1, 2), keepdims=True), 1.e-12)
    return weights, prior


def loss(score, start, weights, prior):
    gaps = score[:, None, :] - score[:, :, None]
    cost = F.softplus(gaps) * weights
    if prior is not None:
        residual = score - start
        change = residual[:, None, :] - residual[:, :, None]
        cost = cost + prior * change.square()
    return cost.sum((1, 2)).mean()


def fit(ds, arm, seed, weights, prior):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = view(ds, arm.split('-')[0])
    model = net(x.shape[-1], False).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    data = [torch.as_tensor(v, device='cuda', dtype=torch.float32)
            for v in (x, ds['start'], weights, prior)]
    trace = []
    for _ in range(6):
        steps = []
        indices = rng.permutation(len(x))
        for offset in range(0, len(x), BATCH):
            ix = torch.as_tensor(indices[offset:offset + BATCH], device='cuda')
            features, b, w, p = [t[ix] for t in data]
            value = loss(preferences(model, features, b), b, w, p if arm == 'XA-P' else None)
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            steps.append(value.detach())
        trace.append(torch.stack(steps).mean().item())
    check(np.isfinite(trace).all(), 'Nonfinite trace')
    return model.eval().cpu(), trace


def identity():
    code = Path(__file__).parent
    names = ('l15_slates.py', 'l15_train.py', 'l15_eval.py', 'l1-5-shift.md')
    files = {name: digest(code / name) for name in names}
    src = receipt('source')
    check(files['l15_slates.py'] == src['code'] and files[names[-1]] == src['protocol'],
          'Source changed after retrieval')
    with chdir(OLD):
        original = receipt('lock')
        check(digest(OUT / 'lock.json') == src['lock']
              and original['cfg'] == digest(OUT / 'config.json')
              and original['train'] == digest(OUT / 'train.json'), 'L1.4 identity')
        verify_training()
    return dict(files=files, features=digest(OUT / 'data.json'), source=src,
                arms=list(ARMS), seeds=list(SEEDS), epochs=6, batch=BATCH, lr=.002)


def train():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Already frozen')
    cfg = identity()
    ds = panel('fit')
    w, p = targets(ds)
    keep = w.sum((1, 2)) > 0
    support = dict(informative=int(keep.sum()), swaps=int((w > 0).sum()),
                   n=len(keep), judgments=int(ds['judged'].sum()))
    print(support)
    if keep.sum() < 512:
        bind(OUT / 'lock.json', dict(config=cfg, support=support, states={}))
        return
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.5 Selection Shift',
                     auto_connect_frameworks={'detect_repository': False,
                                              'pytorch': False, 'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    try:
        task.connect(dict(cfg, support=support))
        start = time.monotonic()
        states, losses = {}, {}
        for arm in ARMS:
            for seed in SEEDS:
                key = f'{arm}-{seed}'
                dest = Path('states') / (key + '.pt')
                check(not dest.exists(), 'Existing state')
                model, trace = fit(ds, arm, seed, w, p)
                torch.save(model.state_dict(), dest)
                states[key] = digest(dest)
                losses[key] = trace
                for epoch, v in enumerate(trace):
                    task.get_logger().report_scalar(arm, str(seed), v, iteration=epoch)
                print(key, trace[0], trace[-1])
        bind(OUT / 'lock.json', dict(config=cfg, support=support, states=states,
                                    losses=losses, seconds=time.monotonic() - start,
                                    peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        task.close()


if __name__ == '__main__':
    train()
