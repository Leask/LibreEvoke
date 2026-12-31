"""L4.19: reconstruct the two exposed panels, without opening new groups."""

from pathlib import Path
import sys

import numpy as np
import torch

from l4_abstain import backbone
from l4_axis_fit import SEEDS
from l4_decide import fit_heads
from l4_joint import view
from l4_ladder import load, prefix, retrieve
from l4_ladder_bank import panels
from l4_ladder_order import order
from l4_repair import verified
from l4_response_fit import enable
from l4_run import check, save
from l4_switch_fresh import fresh_rows, queries


def walk(name, pin, target):
    while True:
        folder, info = verified(name, pin)
        if name == target:
            return folder, info
        nxt, pin = info['source']
        check(int(nxt[1:]) < int(name[1:]), 'Receipt order')
        name = nxt


def judgments(rows):
    return [{k: r[k] for k in ('positive', 'negative', 'group', 'side')}
            for r in rows]


def groups(rows):
    return {r['group'] for r in rows}


def compile_queries(out, label, docs, d, rows, idf, table):
    batch = queries(rows, d)
    heads = fit_heads()
    result = []
    for i, (r, q) in enumerate(zip(rows, batch, strict=True)):
        _, f, data = view(docs, d, r, q, idf)
        x, y = data[2:4]
        check(np.array_equal(y['keys'], table['keys']), 'D96')
        z = dict(keys=x['keys'], live=x['weights'] != 0, base=f)
        for seed in SEEDS:
            _, _, u, c = backbone(*heads, seed, data, False, False)
            check(np.array_equal(c, table[str(seed)]), 'Document drift')
            z[str(seed)] = u
        result.append(z)
        np.savez(out / f'{label}{i}.npz', **z)
    return result


def old_table(out, routes, orders, d, idf):
    bank = load(routes, 'docs')
    keys = bank['keys'][:, :96]
    idx = np.stack([np.searchsorted(w, k)
                    for w, k in zip(d['wide'], keys, strict=True)])
    check(np.array_equal(np.take_along_axis(d['wide'], idx, axis=1), keys),
          'Missing key')
    merit = np.sqrt(np.take_along_axis(d['impact'], idx, axis=1).astype(float)) * idf[keys]
    result = dict(keys=keys, merit=merit, live=bank['live'][:, :96])
    for seed in SEEDS:
        result[str(seed)] = c = bank[str(seed)][:, :96]
        rank = load(orders, str(seed))
        check(np.array_equal(rank['S'], order(c, merit)), 'Static priority drift')
        result[f'S{seed}'] = rank['S'][:, :3]
        result[f'G{seed}'] = rank['G'][:, :3]
        result[f'E{seed}'] = bank[f'e{seed}']
    np.savez(out / 'docs.npz', **result)
    return result


@torch.inference_mode()
def main(out, name, pin):
    enable()
    priorities, r49 = walk(name, pin, 'j49')
    routes, r47 = walk(*r49['source'], 'j47')
    _, r46 = verified(*r47['source'])
    docs, d, prior, _, idf, unit, locked, _, digest = panels(*r46['source'])
    old, _, first = fresh_rows(docs)
    _, r44 = walk(*r46['source'], 'j44')
    check(first == r44['groups'] and digest == r47['groups'], 'Panel hash')
    table = old_table(out, routes, priorities, d, idf)
    views = compile_queries(out, 'a', docs, d, old, idf, table)
    for seed in SEEDS:
        z = load(locked, f'bank{seed}')
        code = z['code'] * z['active'][:, None]
        _, m, _ = retrieve(old, [v['base'] for v in views], unit,
                           [prefix(v, 32) for v in views], prefix(table, 96),
                           [v[str(seed)] for v in views], code, np.arange(len(docs)))
        check(np.array_equal(m, load(locked, f'metrics{seed}')['E']), 'E drift')
    for j, (label, rows) in enumerate(zip('ffbb', prior, strict=True)):
        z = load(routes, f'q{j}')
        np.savez(out / f'{label}{j % 2}.npz', base=z['base'],
                 **{k: z[k][:, :32] for k in ('keys', 'live', *map(str, SEEDS))})
    collection = dict(f=prior[:2], a=old, b=prior[2:])
    all_groups = set()
    for label, (a, b) in collection.items():
        check(judgments(a) == judgments(b) and not (all_groups & groups(a))
              and len(groups(a)) * 3 == len(a), 'Group drift')
        all_groups.update(groups(a))
        save(out / f'{label}.json', judgments(a))
    check(len(all_groups) == 111, 'Train coverage')
    save(out / 'summary.json', dict(source=[name, pin], unit=unit,
                                    prior=[first, digest], families=len(all_groups)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
