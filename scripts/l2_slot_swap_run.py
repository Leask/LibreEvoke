"""CPU-only supply check: replay a single shared D96 index per supervised arm."""

from collections import Counter
import fcntl
import os
import resource
import socket
import sys
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import CODE, ROOT, save
from l2_rank_credit import explicit
from l2_rank_credit_run import DATA, labels
from l2_slot_swap import (ARMS, EPS, SEED, apply, board, combine, decision, endpoints, gains,
                          grades, propose, recall, scan, visits)
from l2_tile_audit import HYBRID, SOURCE, check_sparse, inputs


def replay(q, whole, rows, width=32768):
    n = len(rows)
    check(n == q.shape[0], 'Rows')
    sem = whole[:, :width].tocsr()
    word = whole[:, width:]
    thin = cut(sem, 96)
    fixed = sparse.hstack([thin, word], format='csc')
    work = visits(q, fixed)
    complete = whole.tocsr()
    stats = [Counter() for _ in ARMS]
    audit = Counter()
    actions = {k: [] for k in ARMS}
    measures = {k: np.zeros((n, 2)) for k in ('Cut', *ARMS)}
    for i, s in scan(q, fixed):
        ids, y = grades(rows[i], i)
        options = endpoints(q[i:i + 1], complete, s, ids, width)
        selected, measures['Cut'][i] = propose(s, ids, y, options, stats, audit)
        for j, action in enumerate(selected):
            if action is not None:
                actions[ARMS[j]].append((*action, i))
        if i + 1 in (32, 256, n):
            print('Audited', i + 1, flush=True)
    del complete, fixed
    arms = {'Cut': dict(ndcg=float(measures['Cut'][:, 0].mean()), recall=float(measures['Cut'][:, 1].mean()))}
    payload = dict(Cut=measures['Cut'], visits=work)
    for j, name in enumerate(ARMS):
        accepted = combine(actions[name])
        variant = apply(sem, thin, accepted)
        indexed = sparse.hstack([variant, word], format='csc')
        check((indexed[:, width:] != word).nnz == 0, 'Lexical drift')
        np.testing.assert_array_equal(visits(q, indexed), work)
        predicted = np.zeros(n)
        selected = np.zeros(n, dtype=bool)
        for value, _, _, _, i in accepted:
            predicted[i] = -value
            selected[i] = True
        for i, s in scan(q, indexed):
            ids, y = grades(rows[i], i)
            sub, gain, _, scale = board(s, ids, y)
            result = gains(sub, gain) / scale
            if i < 32:
                np.testing.assert_allclose(result, explicit(s, ids, y) / scale, rtol=0., atol=1.e-12)
            measures[name][i] = result[0], recall(s, ids, y[:, 0])
        change = measures[name][:, 0] - measures['Cut'][:, 0]
        check(stats[j]['flipped'] == stats[j]['flat'] + stats[j]['harm'] + stats[j]['benefit'], 'Accounting')
        info = dict(proposed=len(actions[name]), accepted=len(accepted), keys=len({a[1] for a in accepted}),
                    isolated=float(predicted.mean()), effective=float(predicted.sum() ** 2 / (predicted @ predicted))
                    if accepted else 0., spill_wins=int((change[~selected] > EPS).sum()),
                    spill_losses=int((change[~selected] < -EPS).sum()), spill_sum=float(change[~selected].sum()),
                    selected_sum=float(change[selected].sum()), selected_wins=int((change[selected] > EPS).sum()),
                    selected_losses=int((change[selected] < -EPS).sum()), ndcg=float(measures[name][:, 0].mean()),
                    recall=float(measures[name][:, 1].mean()))
        arms[name] = dict(**info, **dict(stats[j]))
        payload[name] = measures[name]
        payload[name + '_isolated'] = predicted
        payload[name + '_actions'] = np.asarray(accepted, dtype=float).reshape(-1, 5)
        print('Joint replay', name, len(accepted), flush=True)
        del indexed, variant
    pairs, gates = decision(measures, arms['Oracle'])
    return payload, dict(summary=gates, audit=dict(audit), arms=arms, paired=pairs, questions=n,
                         documents=whole.shape[0], judgments=sum(map(len, rows)), semantic=int(thin.nnz),
                         lexical=int(word.nnz), mean_visits=float(work.mean()), p95=float(np.percentile(work, 95)))


def main():
    name, = sys.argv[1:]
    check(name == CODE.name and name.isalnum() and os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    check(code['l2_tile_audit.py'] == '5f6edddb7722e8ddb9881369063848c92bbafc8969cc0782facd80e10ff8bdc2'
          and code['l2_rank_credit_run.py'] == '5fc1fb6c731fc20a1cff2b5373cf2d543a89c1017240b38d94417d7340adba9b'
          and code['l2_rank_credit.py'] == '71b9f34df8e9a9860cb8fc9fe93482644cb747a75422f4a9b4de27fc75382860',
          'Input')
    with (ROOT / 'results/j6403/receipt.json').open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with socket.create_connection(('100.116.110.26', 8008), 1.5):
                raise RuntimeError('ClearML reachable: configure first')
        except OSError:
            print('ClearML unavailable; local record', flush=True)
        os.sched_setaffinity(0, {15})
        path = ROOT / 'logs' / name
        start = time.monotonic()
        details = dict(run=name, stage='L2.69a-judged-slots', data=DATA, parent=HYBRID, source=SOURCE, code=code,
                       seed=SEED)
        lock = save(path.with_suffix('.lock'), details)
        q, base = inputs()
        check_sparse(q, base)
        payload, stats = replay(q, base, labels())
        check(stats['semantic'] == 38702426 and stats['judgments'] == 16263
              and stats['audit']['questions'] == 32, 'Fit identity')
        dst = path.with_suffix('.npz')
        with dst.open('xb') as handle:
            np.savez(handle, **payload)
        with np.load(dst, allow_pickle=False) as z:
            for k, v in payload.items():
                np.testing.assert_array_equal(z[k], v)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        receipt = dict(**details, lock=lock, payload=digest(dst), seconds=time.monotonic() - start,
                       peak_kib=peak, **stats)
        sha = save(path.with_suffix('.json'), receipt)
        print(stats['summary'], flush=True)
        print('Verified receipt', sha, flush=True)


if __name__ == '__main__':
    main()
