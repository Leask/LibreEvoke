"""Post-lock counterfactuals, all with the same single-pass scorer."""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l11_metrics import work
from l12_witness import idle
from l13_eval import bootstrap
from l13_scores import SEEDS
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l19_budget import hybrid
from l19_head import bank, features, with_weights
from l110_balance import STUDY, project
from l110_eval import metrics, read_models, targets
from l110_train import OLD, config


@torch.inference_mode()
def emit(store, role, models):
    base = store[0]
    data = {k: np.empty_like(base.data) for k in models}
    for a in range(0, base.shape[0], 256):
        ptr = base.indptr[a:a + 257]
        ix = slice(ptr[0], ptr[-1])
        owner = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
        owners = torch.as_tensor(owner, device='cuda')
        x = torch.as_tensor(features(store, role, ix), device='cuda')
        w = torch.as_tensor(base.data[ix], device='cuda')
        changed = [w * project(m(x).flatten(), w, owners, len(ptr) - 1, k[0] in 'CMJK')
                   for k, m in models.items()]
        for k, v in zip(data, torch.stack(changed).cpu().numpy(), strict=True):
            data[k][ix] = v
    baseline = np.asarray(base.sum(1)).ravel()
    stats = {}
    result = {'native': base, 'floor': with_weights(base, .75 * base.data)}
    for key, values in data.items():
        mat = with_weights(base, values)
        ratios = values / base.data
        mass = np.asarray(mat.sum(1)).ravel() / np.maximum(baseline, 1.e-12)
        active = mass[baseline > 0]
        stats[key] = dict(mean=float(ratios.mean()), sd=float(ratios.std()),
                          floor=float((ratios < .751).mean()),
                          drift=float(np.max(abs(active - 1.))))
        if key[0] in 'CMJK':
            check(stats[key]['drift'] < .001, 'Rounding or mass drift')
        result[key] = mat
    return result, stats


def side(name, role, models):
    with chdir(Path('.') if name == 'fresh' else OLD):
        store = bank(name, role)
    return emit(store, role, models)


def check_panel(name, lock, prior):
    selected, rows, lq, ld = targets(name)
    lex = (lq @ ld.T).toarray()
    lex *= prior['config']['alpha']
    models = read_models(prior, ['G'])
    if name != 'esci':
        models.update(read_models(lock, STUDY))
    qs, qstats = side(name, 'query', models)
    ds, dstats = side(name, 'document', models)
    qs = {k: q[selected] for k, q in qs.items()}
    prev = receipt(name + '-report')
    path = DATA / (name + '-ranks.npz')
    check(digest(path) == prev['sha'], 'Prior ranks')
    reference = work(qs['native'], ds['native'])
    orders = {}
    with np.load(path) as z:
        for k in ('base', *[f'{a}-{s}' for a in 'GBS' for s in SEEDS]):
            orders[k] = z[k]
    orders['mix'] = hybrid(qs['native'], ds['native'], lex / .5625)
    for k, x in qs.items():
        if k == 'native' or k.startswith('G-'):
            continue
        check(np.array_equal(work(x, ds[k]), reference), 'List visits')
        orders[k] = hybrid(x, ds[k], lex)
        print(name, k, flush=True)
    out = DATA / (name + '-checks.npz')
    check(not out.exists(), 'File exists')
    np.savez_compressed(out, **orders)
    effects = {}
    for k, order in orders.items():
        effects[k], ideal, best = metrics(rows, order, 3. if name == 'wands' else 1.)
    groups = {k: effects[k] for k in ('base', 'floor', 'mix')}
    for k in (*'GBS', *(STUDY if name != 'esci' else [])):
        groups[k] = np.mean([effects[f'{k}-{s}'] for s in SEEDS], axis=0)
    valid = ideal > 0
    panel = dict(keys=np.arange(len(valid)), domains=np.repeat(name, len(valid)), ideal=ideal)

    def means(x):
        return x[valid, :4].mean(0).tolist() + [float(x[best > 0, 4].mean())]

    pairs = [(k, 'base') for k in groups if k != 'base']
    pairs += [('G', 'mix'), ('G', 'floor'), ('mix', 'floor')]
    if name != 'esci':
        pairs += [(a, 'mix') for a in STUDY] + [('J', 'K'), ('J', 'M'), ('M', 'P'), ('M', 'C')]
    comparisons = {}
    for a, b in pairs:
        diff = groups[a] - groups[b]
        comparisons[a + ':' + b] = dict(delta=means(diff), ci=bootstrap(panel, diff[:, 0]))
    summary = {k: means(v) for k, v in groups.items()}
    check(np.allclose(summary['G'], prev['means']['G']), 'Replayed G')
    print(name, {k: round(v[0], 6) for k, v in summary.items()})
    return dict(sha=digest(out), queries=qstats, docs=dstats, means=summary, contrasts=comparisons,
                seeds={k: means(v) for k, v in effects.items()})


def main():
    torch.set_num_threads(1)
    lock, prior = receipt('balance-lock'), receipt('lock')
    check(config() == prior['config'] and digest(OUT / 'lock.json') == lock['config']['lock'], 'Lock')
    for name, sha in lock['config']['files'].items():
        check(digest(Path(__file__).with_name(name)) == sha, name)
    with chdir('extra'):
        trace = verify_trace(lock)
    idle()
    results = {}
    for name in ('fresh', 'wands', 'esci'):
        path = OUT / (name + '-controls.json')
        if not path.exists():
            bind(path, dict(**check_panel(name, lock, prior), lock=digest(OUT / 'balance-lock.json')))
        r = receipt(name + '-controls')
        check(r['lock'] == digest(OUT / 'balance-lock.json') and
              r['sha'] == digest(DATA / (name + '-checks.npz')), 'Invalid checkpoint')
        results[name] = r
    bind(OUT / 'balance.json', dict(results=results, trace=trace, lock=digest(OUT / 'balance-lock.json')))


if __name__ == '__main__':
    main()
