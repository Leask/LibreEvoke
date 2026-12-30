"""L4.18: recover the native support before either reserve truncation."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_axis import trusted
from l4_encode import Encoder
from l4_ps_encode import SUPPLY, questions
from l4_repair import verified
from l4_response_fit import enable
from l4_run import BASE, ROOT, check, save, verify
from l4_switch import setup
from l4_switch_audit import remap
from l4_switch_fresh import documents, select
from l4_views import rephrase
from l4_wikiqa import digest, stable


def panels(name, pin):
    _, audit = verified(name, pin)
    locked, transfer = verified(*audit['source'])
    _, train = verified(*transfer['source'])
    original, info = verified(*train['source'])
    fit, bank, idf, unit, *_ = setup(*info['source'])
    docs, d, seen = documents()
    check([x for x in docs if x['fit']] == bank, 'Fit drift')
    old = [remap(rows, seen) for rows, _, _ in fit]
    sys.path.insert(0, str(BASE / 'L1/cache/exposure-deps'))
    import pyarrow.parquet as pq

    src = verify(ROOT / 'runs/j07', SUPPLY)
    records = pq.read_table(src / 'train.parquet', use_threads=False).to_pylist()
    used = json.loads((src / 'claims.json').read_text())
    batch = select(records, docs, used, trusted(), n=64)
    check(len(used) == 80 and digest(stable(batch[:32])) == transfer['groups'],
          'Transfer prefix')
    roots = {c['group'] for c in batch}
    check(len(roots) == 64 and not roots.intersection(x['group'] for x in bank),
          'Duplicate or fit family')
    fresh = questions(batch[32:])
    rows = old + [fresh, rephrase(fresh, 'B')]
    check(list(map(len, rows)) == [141, 141, 96, 96], 'Unexpected panel')
    return (docs, d, rows, [t[0] for _, _, t in fit], idf, unit, locked,
            original, digest(stable(batch[32:])))


def native(ids, values, gate):
    peak = np.zeros(len(gate), np.float32)
    np.maximum.at(peak, ids, values)
    pooled = (peak * np.maximum(gate, 0)).astype(np.float16)
    return np.flatnonzero(pooled).astype(np.int32)


def replay(enc, out, label, texts, fields, prior):
    role = 'document' if label == 'docs' else 'query'
    indices, rows = [], []
    for i, text in enumerate(texts):
        row, _, _ = enc.row(role, text, reserves=True)
        v, k = enc.picks[0]
        keys = native(k.cpu().numpy(), v.float().cpu().numpy(), enc.gate)
        check(len(keys) == row['active'] and
              np.isin(row['wide'][row['impact'] > 0], keys).all(), 'Pool')
        indices.append(keys)
        if prior is not None:
            check(all(np.array_equal(row[f], prior[f][i]) for f in fields),
                  f'Replay mismatch {label}/{i}')
        if role == 'query':
            rows.append(row)
        if i % 500 == 0:
            print(label, i, flush=True)
    if rows:
        if prior is None:
            for i in reversed(range(len(rows))):
                repeat = enc.row(role, texts[i], reserves=True)[0]
                check(all(np.array_equal(repeat[f], rows[i][f]) for f in fields),
                      'Repeated query drift')
        np.savez(out / f'{label}.npz',
                 **{f: np.stack([r[f] for r in rows]) for f in fields})
    size = list(map(len, indices))
    np.savez(out / f'{label}_pool.npz', ids=np.concatenate(indices),
             ptr=np.cumsum([0] + size))
    return [min(size), float(np.mean(size)), max(size)]


@torch.inference_mode()
def main(out, name, pin):
    enable()
    docs, d, rows, fit, _, _, _, _, groups = panels(name, pin)
    enc = Encoder()
    widths = {'docs': replay(enc, out, 'docs', [x['text'] for x in docs], d, d)}
    for i, view in enumerate(rows):
        label = f'q{i}'
        widths[label] = replay(enc, out, label, [r['query'] for r in view],
                               d, fit[i] if i < 2 else None)
    check(not enc.counts['clipped'], 'Truncation')
    save(out / 'summary.json', dict(source=[name, pin], groups=groups,
                                    widths=widths, replay=enc.counts['rows']))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
