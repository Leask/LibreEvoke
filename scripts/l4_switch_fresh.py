"""One-shot L4.17 TRAIN transfer: freeze all document decisions before new questions."""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_abstain import backbone
from l4_admission import (ARMS, decide, descriptors, masks, predict, price, restore,
                          works)
from l4_axis import BANK, support, trusted
from l4_axis_fit import SEEDS
from l4_choice import dictionary
from l4_decide import fit_heads
from l4_encode import Encoder
from l4_joint import requirements, view
from l4_judge import interval
from l4_kp_eval import frozen
from l4_perspectrum import SIDES, distinct
from l4_ps_encode import SUPPLY, data, parent, questions
from l4_repair import inputs, verified
from l4_response_fit import enable
from l4_run import BASE, ROOT, check, save, verify
from l4_score import array_digest, encoded
from l4_switch import freeze, inspect, setup, walk
from l4_views import rephrase
from l4_wikiqa import digest, normalized, stable


def select(records, docs, used, good, n=32):
    index = {normalized(d['text']): j for j, d in enumerate(docs)}
    claims, labels = {}, defaultdict(lambda: defaultdict(list))
    for row in records:
        meta = json.loads(row['metadata'])
        cid = str(meta['claim_id'])
        claims[cid] = row['sentence1'].strip()
        key = normalized(row['sentence2'])
        labels[cid][row['labels']].append((key, set(map(str, meta['native_cluster']))))
    eligible = {}
    for cid in sorted(claims, key=lambda c: digest('L410:claim:' + c)):
        groups = [labels[cid][k] for k in SIDES]
        sides = [sorted({index[key] for key, _ in side}) for side in groups]
        clusters = [set().union(*(ids for _, ids in side)) for side in groups]
        if set(sides[0]) & set(sides[1]) or clusters[0] & clusters[1]:
            continue
        if not all(any(distinct(a, b) for a, b in combinations(side, 2)) for side in groups):
            continue
        roots = {docs[j]['group'] for side in sides for j in side}
        check(len(roots) == 1, 'Cross-group label')
        root = next(iter(roots))
        eligible.setdefault(root, dict(group=root, claim=claims[cid], sides=sides))
    order = sorted(eligible, key=lambda r: digest('L410:group:' + r))
    check(all(dict(eligible[r], dev=entry['dev']) == entry
              for r, entry in zip(order[:len(used)], used, strict=True)), 'Group drift')
    fresh = []
    for root in order[len(used):]:
        item = eligible[root]
        clean = [[j for j in side if (item['claim'], normalized(docs[j]['text']), name) in good]
                 for name, side in zip(SIDES, item['sides'], strict=True)]
        if all(clean):
            fresh.append(dict(item, sides=clean, dev=False))
        if len(fresh) == n:
            break
    check(len(fresh) == n and not {d['group'] for d in used} & {d['group'] for d in fresh},
          'Insufficient disjoint families')
    return fresh


def fresh_rows(docs):
    sys.path.insert(0, str(BASE / 'L1/cache/exposure-deps'))
    import pyarrow.parquet as pq

    source = verify(ROOT / 'runs/j07', SUPPLY)
    records = pq.read_table(source / 'train.parquet', use_threads=False).to_pylist()
    used = json.loads((source / 'claims.json').read_text())
    check(len(used) == 80, 'Prior groups')
    fresh = select(records, docs, used, trusted())
    rows = questions(fresh)
    groups = {c['group'] for c in fresh}
    mask = np.array([d['group'] in groups for d in docs])
    check(not any(d['fit'] for d in docs if d['group'] in groups), 'Fit overlap')
    return [rows, rephrase(rows, 'B')], mask, digest(stable(fresh))


def documents():
    docs, _ = data()
    src, _, _ = parent('j10', BANK, 'bank')
    enc = encoded(src, 'document', [d['text'] for d in docs])
    d = {k: enc[k] for k in ('keys', 'weights', 'wide', 'impact', 'origin', 'pos', 'context')}
    return docs, d, np.array([x['fit'] for x in docs])


def compile_bank(path, meta, origin, fit, d, seen, query_data, idf, heads, atoms, seed):
    q, _, x, _, sign, centroid = query_data
    y = support(d, idf, 96)
    _, _, _, c = backbone(*heads, seed, (q, d, x, y, sign, centroid), False, False)
    values = inputs(d, y, idf, c, 'E')
    z = freeze(seed, origin[0], origin[1], fit['results'][str(seed)]['cut'],
               values, y['keys'], c, atoms)
    features = descriptors(d, y, idf, z, atoms)
    prob, sham = [predict(restore(path, f'{a}{seed}', features.shape[1], seed), features)
                  for a in 'EP']
    info = meta['results'][str(seed)]
    with np.load(path / f'{seed}.npz', allow_pickle=False) as ref:
        charge = price(y, z['code'], ref['histogram']) / info['scale']
        e = decide(prob, charge, info['cut'])
        check(np.array_equal(z['old'][seen], ref['O']) and np.array_equal(e[seen], ref['E'])
              and np.array_equal(prob[seen], ref['prob']) and np.array_equal(sham[seen], ref['sham'])
              and array_digest(z['code'][seen] * e[seen, None]) == info['signature'], 'Gate drift')
    with np.load(origin[2] / f'{seed}.npz', allow_pickle=False) as ref:
        check(all(np.array_equal(z[k][seen], ref[k]) for k in ('c', 'code', 'old')),
              'Fit index changed')
    return dict(code=z['code'], priority=z['priority'], old=z['old'], active=e,
                prob=prob, sham=sham, charge=charge, c=c)


@torch.inference_mode()
def queries(panels, fields):
    encoder = Encoder()
    results = []
    for rows in panels:
        arrays = [encoder.row('query', r['query'], reserves=True)[0] for r in rows]
        for i in reversed(range(len(rows))):
            again = encoder.row('query', rows[i]['query'], reserves=True)[0]
            check(all(np.array_equal(again[k], arrays[i][k]) for k in fields), 'Repeat drift')
        results.append({k: np.stack([a[k] for a in arrays]) for k in fields})
    check(not encoder.counts['clipped'], 'Truncated input')
    return results


def diagnose(views, z, unit, seen, fresh):
    flags, safe, need = [], [], []
    for j, (rows, base, _) in enumerate(views):
        limit, gap = requirements(rows, base / unit)
        gain = z['bonus'][j] / unit
        need.append(gap.any(0))
        flags.append((gain >= gap - 1e-6).all(0))
        safe.append((gain <= limit + 1e-6).all(0))
    asked = need[0] & need[1]
    possible = asked & flags[0] & flags[1]
    clean = possible & safe[0] & safe[1]
    e = z['active']
    parts = {}
    for k, group in [('seen', seen), ('fresh', fresh), ('rest', ~(seen | fresh))]:
        mask = e & group
        parts[k] = [int(group.sum()), int(mask.sum()), int(z['counts'][:, :, mask].sum())]
    return dict(asked=int(asked.sum()), possible=int(possible.sum()), safe=int(clean.sum()),
                opened=int((e & possible).sum()), protected=int((e & clean).sum()), parts=parts)


def evaluate(out, z, views, work, heads, unit, info, seen, fresh, seed):
    queries_ = []
    for _, _, data_ in views:
        _, _, u, c = backbone(*heads, seed, data_, False, False)
        check(np.array_equal(c, z['c']), 'Query dependent document')
        queries_.append(u)
    z.update(basic=work, u=np.stack(queries_))
    raw = [walk(*v[2][2:4], u, z['code'], unit)
           for v, u in zip(views, queries_, strict=True)]
    z['bonus'], z['counts'] = [np.stack(group) for group in zip(*raw, strict=True)]
    policies = masks(z['prob'], z['sham'], z['charge'], info['cut'], z, works(z), seed)
    check(np.array_equal(policies['E'], z['active']), 'Test recalibration')
    stats, metrics = {}, {}
    for arm, mask in policies.items():
        stats[arm], metrics[arm] = inspect(views, unit, z, mask)
    diag = diagnose(views, z, unit, seen, fresh)
    check(stats['E']['dual'] <= diag['opened'], 'Exceeds independent upper bound')
    np.savez(out / f'metrics{seed}.npz', **metrics)
    np.savez(out / f'masks{seed}.npz', **policies)
    return dict(stats=stats, diag=diag), metrics


def compare(results, metrics):
    avg = {k: np.mean([m[k] for m in metrics], 0) for k in ARMS}
    diff = {k: interval(avg['E'][:, 0] - v[:, 0]) for k, v in avg.items() if k != 'E'}
    recall = interval(avg['E'][:, 1] - avg['F'][:, 1])
    ok = diff['N'][1] > 0 and all(diff[k][0] > 0 for k in 'FOPB') and recall[1] >= -.002
    for r in results.values():
        new, old = r['stats']['E'], r['stats']['O']
        ok &= new['pairs'] <= old['pairs'] and all(
            new['work'][k] <= old['work'][k] for k in ('total', 'p95'))
    return dict(d10=diff, recall=recall, admitted=bool(ok))


def main(out, name, pin):
    enable()
    path, meta = verified(name, pin)
    check(meta['admitted'], 'No transfer permission')
    source, prev = verified(*meta['source'])
    a, _, idf, unit, selector, gate, _, _, fit, _ = setup(*prev['source'])
    docs, d, seen = documents()
    heads, atoms = fit_heads(), dictionary()
    banks = {}
    for seed in SEEDS:
        z = compile_bank(path, meta, (selector, gate, source), fit, d, seen,
                         a[0][2], idf, heads, atoms, seed)
        np.savez(out / f'bank{seed}.npz', **z)
        banks[seed] = z
    print('Index locked', len(docs))
    panels, fresh, digest_ = fresh_rows(docs)
    q = queries(panels, a[0][2][0])
    views = [view(docs, d, rows, enc, idf) for rows, enc in zip(panels, q, strict=True)]
    work = np.stack([sum(frozen(docs, rows, data_[0], d)[1:]) for rows, _, data_ in views])
    results, metrics = {}, []
    for seed in SEEDS:
        rec, mat = evaluate(out, banks[seed], views, work, heads, unit, meta['results'][str(seed)],
                            seen, fresh, seed)
        results[str(seed)] = rec
        metrics.append(mat)
    save(out / 'summary.json', dict(results=results, source=[name, pin], groups=digest_,
                                    labels=sum(len(r['positive']) for r in panels[0] if r['side'] != 2),
                                    **compare(results, metrics)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
