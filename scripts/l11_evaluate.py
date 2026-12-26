"""L1.1f: preregistered tuning followed by paired development / transfer checks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from l1_encode import bind, check, digest, write_json
from l11_metrics import (Panel, SEEDS, cut, interval, lexical, macro, metrics,
                         top, unit, work)
from l11_models import DK, Impact, MODES, QK, TopK, impact_inputs


def relative(x):
    return x / np.maximum(x.max(1, keepdims=True), 1.e-8)


def budget(q, fit, ratio=.67, variance=False):
    """Spend a fraction of expected posting work on high-impact atoms."""
    n = fit.shape[0]
    costs = np.bincount(fit.indices, minlength=fit.shape[1]) + 1
    energy = np.asarray(fit.power(2).sum(0)).ravel()
    # Estimate impact per unit of work; unseen terms use a smooth prior.
    value = np.sqrt((energy + energy.sum() / len(energy)) / n) / costs
    if variance:
        mean = np.asarray(fit.sum(0)).ravel() / n
        # Under independent coordinates the expected squared document-pair
        # score gap is 2 * sum(q_i^2 Var[d_i]). Greedy cost approximation only.
        value = np.sqrt(np.maximum(energy / n - mean**2, 0.) / costs)
    out = q.tocsr(copy=True)
    for start, stop in zip(out.indptr[:-1], out.indptr[1:]):
        ids, weight = out.indices[start:stop], out.data[start:stop]
        if not len(ids):
            continue
        order = np.lexsort((ids, -weight * value[ids]))
        spent = np.cumsum(costs[ids[order]])
        keep = spent <= ratio * spent[-1]
        keep[0] = True
        weight[order[~keep]] = 0.
    out.eliminate_zeros()
    return out


def select(summary, prefix, anchor, cheap):
    ref = summary[anchor]
    valid = []
    for name, row in summary.items():
        if not (name == anchor or name.startswith(anchor + ':') or name.startswith(prefix)):
            continue
        if row['r100'] < ref['r100'] - .01:
            continue
        if cheap and (row['work'] > .75 * ref['work'] or row['size'] > ref['size']):
            continue
        valid.append((-row['ndcg'], row['work'], row['size'], name))
    return min(valid)[-1] if valid else None


def summarize(rows, domains):
    values = {key: np.mean([row[key] for row in rows], axis=0) for key in rows[0]}
    summary = {k: macro(v, domains) for k, v in values.items()}
    summary['p95_work'] = float(np.mean([np.percentile(r['work'], 95) for r in rows]))
    summary['seed_ndcg'] = [macro(x['ndcg'], domains) for x in rows]
    summary['domain_ndcg'] = {str(k): float(values['ndcg'][domains == k].mean())
                              for k in np.unique(domains)}
    return values, summary


@torch.inference_mode()
def sae(model, x, k):
    codes = []
    for start in range(0, len(x), 256):
        code = model(torch.as_tensor(x[start:start + 256], device=model.center.device), k)
        codes.append(sparse.csr_matrix(code.cpu().numpy()))
    return sparse.vstack(codes, format='csr')


@torch.inference_mode()
def impact(model, q, fit):
    _, raw, features = impact_inputs(q, fit)
    scale = model(torch.from_numpy(features)).numpy()
    out = q.copy()
    out.data *= scale[raw > 0.]
    return out


def restore(folder, name, device):
    state = torch.load(folder / (name + '.pt'), map_location='cpu', weights_only=True)
    if name.startswith('impact'):
        net = Impact()
    else:
        net = TopK(state['center'])
    net.load_state_dict(state, strict=True)
    return net.eval().to(device)


def evaluate(panel, base, split, root, report, selected=None, device='cpu'):
    ids = panel.ids(split)
    domains = panel.domain[ids]
    truth = panel.gold[ids]
    current_fit = base.ids('fit', docs=True)
    rows = defaultdict(list)
    query, docs = panel.vectors('9B')
    query = query[ids]
    teacher = query @ docs.T
    reference = top(teacher, 10)
    fit_dense = docs[current_fit] if panel is base else base.vectors('9B')[1][current_fit]

    def record(name, scores, count=0., size=0.):
        entry = metrics(scores, truth, reference)
        entry.update(work=np.broadcast_to(count, (len(ids),)),
                     size=np.full(len(ids), size, dtype=float))
        rows[name].append(entry)

    record('9B', teacher)
    for dim in [256, 1024]:
        record(f'9B-{dim}', unit(query[:, :dim]) @ unit(docs[:, :dim]).T)
    for tag in ('pplx', '5B'):
        q, d = panel.vectors(tag)
        record(tag, q[ids] @ d.T)
    lq, ld = lexical([panel.q[i] for i in ids], panel.d)
    lex = (lq @ ld.T).toarray()
    lw = work(lq, ld)
    record('bm25', lex, lw, ld.nnz)
    sq, sd = panel.vectors('sparseup')
    record('sparseup', (sq[ids] @ sd.T).toarray(), work(sq[ids], sd), sd.nnz)
    sq, sd = panel.vectors('slideon')
    sq = sq[ids]
    fit_slide = sd[current_fit] if panel is base else base.vectors('slideon')[1][current_fit]

    def sparse_runs(name, q, d, fit, controls=False):
        arms = {'': q}
        if controls:
            if selected is None or name + ':df' in selected:
                arms['df'] = budget(q, fit)
            if selected is None or name + ':gap' in selected:
                arms['gap'] = budget(q, fit, variance=True)
            arms['half'] = cut(q, QK // 2 if name.startswith('sae-') else 32)
        for suffix, query_row in arms.items():
            arm = name if not suffix else name + ':' + suffix
            if suffix and selected is not None and arm not in selected:
                continue
            scores = (query_row @ d.T).toarray()
            count = work(query_row, d)
            record(arm, scores, count, d.nnz)
            if suffix or not controls:
                continue
            for alpha in (.1, .25):
                fused = f'{name}:lex{alpha}'
                if selected is None or fused in selected or name == 'slideon':
                    record(fused, (1 - alpha) * relative(scores) + alpha * relative(lex),
                           count + lw, d.nnz + ld.nnz)

    sparse_runs('slideon', sq, sd, fit_slide, True)
    for seed in SEEDS:
        print(split, seed, flush=True)
        folder = root / str(seed)
        for mode in MODES:
            name = 'impact-' + mode
            net = restore(folder, name, 'cpu')
            sparse_runs(name, impact(net, sq, fit_slide), sd, fit_slide, True)
        for name in ['random', 'recon'] + ['sae-' + m for m in MODES]:
            model = restore(folder, name, device)
            q, d = sae(model, query, QK), sae(model, docs, DK)
            # Control the need to compute FIT DF again when testing transfer.
            controls = name.startswith('sae-')
            fit = None
            if controls and (selected is None or name + ':df' in selected
                             or name + ':gap' in selected):
                fit = d[current_fit] if panel is base else sae(model, fit_dense, DK)
            sparse_runs(name, q, d, fit, controls)
            del model

    summary, avg = {}, {}
    for key, entry in rows.items():
        avg[key], summary[key] = summarize(entry, domains)
    if selected is not None:
        for name in sorted(set(selected) | {'slideon', '5B', '9B', 'pplx', 'sparseup'}):
            for ref in ('slideon', '9B', 'pplx'):
                diff = avg[name]['ndcg'] - avg[ref]['ndcg']
                summary[name]['vs_' + ref] = dict(
                    delta=macro(diff, domains), ci95=interval(diff, domains),
                    wins=int((diff > 1.e-8).sum()), losses=int((diff < -1.e-8).sum()))
    write_json(report / (split + '.json'), summary)
    np.savez_compressed(report / (split + '.npz'), ids=ids, domains=domains,
                        **{f'{name}.{key}': v for name, result in avg.items()
                           for key, v in result.items()})
    return summary


def main(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    panel = Panel('panel')
    root, report = args.train, args.report
    report.mkdir(exist_ok=True)
    check(digest(panel.path) == json.loads((root / 'config.json').read_text())['panel'],
          'training panel')
    files = json.loads((root / 'done.json').read_text())['checkpoints']
    check(len(files) == 30 and all(digest(root / p) == h for p, h in files.items()),
          'checkpoint mismatch')
    lock = report / 'selection.json'
    identity = dict(panel=digest(panel.path), training=digest(root / 'done.json'),
                    code={p.name: digest(p) for p in Path(__file__).parent.glob('l11_*.py')})
    if not args.reveal:
        check(not lock.exists(), 'selection is frozen')
        summary = evaluate(panel, panel, 'tune', root, report, device=args.device)
        choices = {}
        for prefix, anchor in [('impact-', 'slideon'), ('sae-', 'recon')]:
            for cheap in (False, True):
                choices[prefix + ('cheap' if cheap else 'quality')] = select(
                    summary, prefix, anchor, cheap)
        bind(lock, dict(identity=identity, choices=choices))
        print(choices)
        return
    selection = json.loads(lock.read_text())
    check(identity == selection['identity'], 'changed after selection')
    selected = set(selection['choices'].values()) - {None}
    selected.update(('slideon:df', 'slideon:gap', 'slideon:half', 'slideon:lex0.1',
                     'slideon:lex0.25', 'impact-wemm', 'impact-labels', 'impact-pplx',
                     'impact-separate', 'sae-wemm', 'sae-labels', 'sae-pplx',
                     'sae-separate', 'recon', 'random'))
    for split in ('dev', 'transfer'):
        data = panel if split == 'dev' else Panel('fresh')
        evaluate(data, panel, split, root, report, selected, args.device)
    write_json(report / 'done.json',
               dict(selection=digest(lock), transfer=digest(Path('data/fresh.json'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=Path, default=Path('train'))
    parser.add_argument('--report', type=Path, default=Path('results'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--reveal', action='store_true')
    main(parser.parse_args())
