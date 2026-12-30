"""L4.15: localize lost fit repairs. No updates, threshold changes or dev."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

from l4_abstain import backbone, read
from l4_abstain_eval import actions
from l4_axis import WIDTH, calibration, panel, routes
from l4_axis_fit import SEEDS, mean_context
from l4_decide import ROUTE, fit_heads
from l4_kp_eval import frozen
from l4_ps_eval import measures
from l4_repair import ARMS, CERT, compile_codes, infer, inputs, network, verified
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest


def attrition(rows, base, claims, opened, capacity, change, forced):
    """Disjoint first failure per certified positive; no use of its teacher logit."""
    counts = Counter()
    correct = 0
    for i, p in zip(*np.nonzero(claims), strict=True):
        neg = rows[i]['negative']
        old = base[i, neg].max()
        check(base[i, p] <= old and capacity[i, p] + 1e-12 >= change[i, p], 'Bound')
        if not opened[p]:
            failure = 'document'
        elif base[i, p] + capacity[i, p] <= old:
            failure = 'support'
        elif base[i, p] + change[i, p] <= old:
            failure = 'amount'
        elif base[i, p] + change[i, p] <= (base[i, neg] + change[i, neg]).max():
            failure = 'competition'
        else:
            failure = 'fixed'
        counts[failure] += 1
        correct += int(base[i, p] + forced[i, p] > (base[i, neg] + forced[i, neg]).max())
    check(sum(counts.values()) == int(claims.sum()), 'Case count')
    return dict(first=counts, forced_support=correct)


def slots(rows, keys, oracle, claims, c, pred, cuts, codes):
    doc, key, _ = pred
    marked = oracle != 0
    valid = c != 0
    opened = (doc >= cuts[0]) & valid.any(1)
    target = marked.any(1)
    # Evaluate key order with the true count supplied, without reading another panel.
    overlap = 0
    for p in np.flatnonzero(target):
        order = np.argsort(-np.where(valid[p], key[p], -np.inf), kind='stable')
        overlap += int(marked[p, order[:marked[p].sum()]].sum())
    occurrences = {}
    events = []
    for i, p in zip(*np.nonzero(claims), strict=True):
        for j in np.flatnonzero(marked[p]):
            k = int(keys[p, j]) + WIDTH * int(c[p, j] < 0)
            occurrences.setdefault(k, set()).add(rows[i]['group'])
            events.append(k)
    return dict(required=int(marked.sum()), open=int(opened.sum()),
                true_open=int((target & opened).sum()), emitted=int((codes != 0).any(1).sum()),
                true_emitted=int((target & (codes != 0).any(1)).sum()),
                retained_docs=int(marked[opened].sum()), recovered=int((marked & (codes != 0)).sum()),
                exact_count_hits=overlap, distinct=len(occurrences),
                same_key_elsewhere=sum(len(occurrences[k]) > 1 for k in events))


def main(out, name, pin):
    enable()
    trained, info = verified(name, pin)
    source, cert = verified('j30', CERT)
    check(info['oracle'] == CERT and not info['admitted'], 'Fit-only failure replay')
    docs, rows, q, d = panel(False)
    base = frozen(docs, rows, q, d)[0]['F']
    check(cert['base'] == array_digest(base) and not any(r['dev'] for r in rows), 'Wrong panel')
    src, records = fit_heads()
    idf, unit = calibration('j18', ROUTE)
    x, y, signs, _, _ = routes(q, d, rows, idf)
    data = q, d, x, y, signs, mean_context(q)
    summary = {}
    for seed in SEEDS:
        _, _, u, c = backbone(src, records, seed, data, False, True)
        full = read(x, y, u, c, unit)[0]
        for arm in ARMS:
            key = f'{arm}{seed}'
            label = 'W' if arm == 'W' else 'E'
            record = info['heads'][key]
            with np.load(source / f'{seed}.npz', allow_pickle=False) as z:
                oracle, claims = z[label], z[label + '_repairs']
            net = network(seed, 'cuda')
            with np.load(trained / f'{key}.npz', allow_pickle=False) as z:
                net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
            pred = infer(net.eval(), inputs(d, y, idf, c, arm), c)
            codes = compile_codes(pred, c, record['cuts'])
            check(array_digest(codes) == record['signature'], 'Fitted code drift')
            change, visits, size = read(x, y, u, codes, unit)
            metrics = measures(base + change, rows).mean(0).tolist()
            check(metrics == record['metrics'] and
                  actions(rows, base, full, change) == record['actions'], 'Replay drift')
            cap = read(x, y, u, np.where(codes != 0, c, 0).astype(np.int8), unit)[0]
            forced = np.rint(pred[2] * c * (oracle != 0)).astype(np.int8)
            force = read(x, y, u, forced, unit)[0]
            opened = pred[0] >= record['cuts'][0]
            audit = attrition(rows, base, claims, opened, cap, change, force)
            slot = slots(rows, y['keys'], oracle, claims, c, pred, record['cuts'], codes)
            summary[key] = dict(audit, slots=slot, size=size, visits=int(visits.sum()))
    save(out / 'summary.json', dict(parent=pin, heads=summary))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
