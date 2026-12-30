"""Freeze H, G and E; route ONLY additional reserve slots in equal-size blocks."""

from pathlib import Path
import sys

import numpy as np
import torch

from l4_axis import support
from l4_axis_fit import SEEDS, features, network
from l4_decide import fit_heads
from l4_joint import view
from l4_ladder_bank import panels
from l4_repair import verified
from l4_response import blocks
from l4_response_fit import enable
from l4_run import check, save


def routes(table, idf, width):
    merit = np.sqrt(table['impact'].astype(float)) * idf[table['wide']]
    order = np.argsort(-merit, kind='stable')
    check(order.shape[1] == 4 * width, 'Reserve shape')
    i = np.arange(len(order))[:, None]
    for slots in np.split(order, 4, axis=1):
        j = np.sort(slots)
        yield dict(keys=table['wide'][i, j], pos=table['origin'][i, j],
                   weights=(merit[i, j] > 0).astype(np.float32))


def extend(source, idf, heads, signs=None):
    width = 96 if signs is None else 32
    pieces, stats = [], []
    for route in routes(source, idf, width):
        if not pieces:
            first = support(source, idf, width)
            check(all(np.array_equal(route[f], first[f]) for f in first), 'Prefix')
        live = route['weights'] > 0
        if signs is not None:
            live[signs == 0] = False
        pos = route['pos']
        found = (pos >= 0) & (pos[:, :, None] == source['pos'][:, None, :]).any(2)
        stats.append([int((live & ~found).sum()), int(live.sum())])
        x = torch.as_tensor(features(source, route), device='cuda')
        gate = torch.as_tensor(route['weights'], device='cuda')
        if signs is not None:
            gate = gate * torch.as_tensor(signs[:, None], device='cuda')
        part = dict(keys=route['keys'], live=live)
        for seed, net in heads.items():
            scores = blocks(net[int(signs is None)], x).squeeze(-1) * gate
            check(torch.isfinite(scores).all() and (scores.abs() <= 1).all(), 'Head')
            if signs is None:
                scores = (scores * 127.).round().to(torch.int8)
            part[str(seed)] = scores.cpu().numpy()
        pieces.append(part)
    merged = {k: np.hstack([r[k] for r in pieces]) for k in pieces[0]}
    check(np.array_equal(np.sort(merged['keys'], axis=1), source['wide']),
          'Reserve key lost')
    return merged, stats


@torch.inference_mode()
def main(out, name, pin):
    enable()
    src, replay = verified(name, pin)
    docs, d, rows, _, idf, unit, locked, original, groups = panels(*replay['source'])
    check(groups == replay['groups'], 'Family hash')
    root, _ = fit_heads()
    heads = {}
    for seed in SEEDS:
        net = network(seed, 'cuda')
        with np.load(root / f'H{seed}.npz', allow_pickle=False) as z:
            net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
        heads[seed] = net.eval()
    wide, missing = extend(d, idf, heads)
    stats = dict(docs=missing)
    for seed in SEEDS:
        with np.load(locked / f'bank{seed}.npz', allow_pickle=False) as z:
            check(np.array_equal(wide[str(seed)][:, :96], z['c']), 'Changed D96')
            wide[f'g{seed}'] = z['code']
            wide[f'e{seed}'] = z['active']
    np.savez(out / 'docs.npz', **wide)
    for i, r in enumerate(rows):
        with np.load(src / f'q{i}.npz', allow_pickle=False) as z:
            q = dict(z)
        _, base, (_, _, x, y, signs, _) = view(docs, d, r, q, idf)
        query, stats[f'q{i}'] = extend(q, idf, heads, signs)
        for ref, actual, w in [(x, query, 32), (y, wide, 96)]:
            check(np.array_equal(ref['keys'], actual['keys'][:, :w]) and
                  np.array_equal(ref['weights'], actual['live'][:, :w]), 'Route')
        if i < 2:
            for seed in SEEDS:
                with np.load(original / f'{seed}.npz', allow_pickle=False) as z:
                    check(np.array_equal(z['u'][i], query[str(seed)][:, :32]),
                          'Changed Q32')
        else:
            for seed in SEEDS:
                check(not query[str(seed)][2::3].any(), 'Neutral query')
        np.savez(out / f'q{i}.npz', base=base, **query)
    save(out / 'summary.json', dict(source=[name, pin], groups=groups,
                                    unit=unit, missing=stats))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
