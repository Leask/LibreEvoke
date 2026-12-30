"""Independent directional posting support, using one frozen wide encoding."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from l4_kp_eval import frozen, measure
from l4_ps_bounds import extreme
from l4_ps_encode import SUPPLY, data, parent, request, texts
from l4_ps_judge import pair_stats, triplets
from l4_ps_votes import ballot
from l4_run import BASE, ROOT, check, save, verify
from l4_score import encoded, semantic, stats, traverse
from l4_wikiqa import normalized

BANK = 'c23bba0bf2a18b1f2d4748dae9b1e9af97f4999745823a821f122c0ee016d294'
WIDTH = 32768


def intent(query):
    # Explicit request syntax, never the judgment or the row's position.
    for i, sign in enumerate((1, -1)):
        prefix = request(i, '')
        if query.startswith(prefix) and query[len(prefix):].strip():
            return sign
    return 0


def trusted():
    sys.path.insert(0, str(BASE / 'L1/cache/exposure-deps'))
    import pyarrow.parquet as pq

    src = verify(ROOT / 'runs/j07', SUPPLY)
    votes = defaultdict(list)
    for item in pq.read_table(src / 'train.parquet', use_threads=False).to_pylist():
        a, n, _ = ballot(item)
        key = (item['sentence1'].strip(), normalized(item['sentence2']), item['labels'])
        votes[key].append(a >= 2 and 2 * a > n)
    return {k for k, v in votes.items() if all(v)}


def panel(dev):
    docs, rows = data()
    src, _, _ = parent('j10', BANK, 'bank')
    batch = texts(docs, rows, False)
    qi, items = [], []
    idx = [j for j, d in enumerate(docs) if dev or d['fit']]
    dest = {j: k for k, j in enumerate(idx)}
    good = None if dev else trusted()
    for i, a, b, _ in triplets(rows):
        if rows[i]['dev'] != dev:
            continue
        if not dev:
            claim = rows[i]['query'][len(request(0, '')):]
            a, b = [[j for j in side if (claim, normalized(docs[j]['text']), name) in good]
                    for side, name in ((a, 'SUPPORT'), (b, 'UNDERMINE'))]
            if not a or not b:
                continue
        for k, (hi, lo) in enumerate(((a, b), (b, a), (sorted(a + b), []))):
            items.append(dict(rows[i + k], positive=[dest[j] for j in hi],
                              negative=[dest[j] for j in lo]))
            qi.append(i + k)
    check(len(items) >= 96 and len(idx) == (2404 if dev else 450), 'Unexpected panel')

    def subset(role, order):
        return {k: x[order] for k, x in encoded(src, role, batch[role]).items()
                if k in ('keys', 'weights', 'wide', 'impact', 'origin', 'pos', 'context')}

    return [docs[j] for j in idx], items, subset('query', qi), subset('document', idx)


def prior(d):
    df = np.bincount(d['wide'][d['impact'] > 0], minlength=WIDTH)
    return np.minimum(4., np.log1p((len(d['wide']) + 1) / (df + 1)))


def support(table, idf, width):
    merit = np.sqrt(table['impact'].astype(float)) * idf[table['wide']]
    order = np.sort(np.argsort(-merit, kind='stable')[:, :width])
    i = np.arange(len(order))[:, None]
    keys = table['wide'][i, order]
    check((np.diff(keys, axis=1) > 0).all(), 'Noncanonical route keys')
    return dict(keys=keys, weights=(merit[i, order] > 0).astype(np.float32),
                pos=table['origin'][i, order])


def routes(q, d, rows, idf):
    x, y = support(q, idf, 32), support(d, idf, 96)
    signs = np.array([intent(r['query']) for r in rows], np.float32)
    x['weights'][signs == 0] = 0
    counts, work = traverse(semantic(x), semantic(y))
    return x, y, signs, counts, work


def links(counts, rows):
    return np.concatenate([counts[i:i + 2, ids].ravel() for i, _, _, ids in triplets(rows)])


def ceiling(scores, rows, bound):
    relaxed = dict(F=scores['F'], sae=bound / .2)
    return {k: extreme(relaxed, rows, flag) for k, flag in [('known', False), ('all', True)]}


def screen(out):
    docs, rows, q, d = panel(False)
    scores, wl, ws = frozen(docs, rows, q, d)
    idf = prior(d)
    x, y, signs, counts, work = routes(q, d, rows, idf)
    known = links(counts, rows)
    check(np.array_equal(signs.reshape(-1, 3), np.tile([1, -1, 0], (len(rows) // 3, 1))),
          'Template contract')
    scale = np.median(np.sort(scores['F'][signs != 0])[:, -10:].mean(1))
    unit = float(.60 * scale / max(1., np.median(known)))
    old = ceiling(scores, rows, .20 * scores['sae'])
    new = ceiling(scores, rows, unit * counts)
    f = measure(scores['F'], rows)[signs != 0].mean(0)
    coverage = float(np.mean(known > 0))
    allowed = (coverage >= .8 and new['known']['dual'] - old['known']['dual'] >= .05
               and new['known']['d10'] > f[0] and new['known']['r100'] >= f[1])
    np.save(out / 'idf.npy', idf, allow_pickle=False)
    save(out / 'summary.json', dict(admitted=bool(allowed), unit=unit, scale=float(scale),
                                    groups=len(rows) // 3, labels=len(known) // 2,
                                    links=float(np.median(known)), coverage=coverage,
                                    F=f.tolist(), dual=float(pair_stats(scores['F'], rows)[:, 1].mean()),
                                    old=old, new=new, work=stats(wl + ws), extra=stats(work)))


def calibration(name, pin):
    src = verify(ROOT / 'runs' / name, pin)
    info = json.loads((src / 'summary.json').read_text())
    check(info['admitted'] and (src.parent / 'src/l4_axis.py').read_bytes() ==
          Path(__file__).read_bytes(), 'No qualified route')
    return np.load(src / 'idf.npy', allow_pickle=False), info['unit']


if __name__ == '__main__':
    screen(Path(sys.argv[1]))
