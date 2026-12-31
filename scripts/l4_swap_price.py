"""L4.20 retrospective: do useful edits spend work that other edits save?"""

from pathlib import Path
import sys

import numpy as np

from l4_ladder import load
from l4_repair import verified
from l4_run import check, save
from l4_swap import EPS, ROLES, SEEDS, inputs, panel
from l4_swap_fit import FOLDS
from l4_swap_joint import joint, subset


def bins(m, moves):
    value = sum(m[k][moves] for k in ROLES)
    work = m['visits'][moves]
    useful = ((m['own'][moves] > EPS) & (value > EPS) &
              (m['loss'][moves] == 0) & (m['exits'][moves] == 0))
    parts = {'free': useful & (work <= 0), 'spend': useful & (work > 0),
             'rest': ~useful}
    result = {k: dict(count=int(ok.sum()), visits=int(work[ok].sum()),
                      gain=float(value[ok].sum())) for k, ok in parts.items()}
    return useful, result


def main(out, name, pin):
    _, parts = verified(name, pin)
    _, verify = verified(*parts['source'])
    _, last = verified(*verify['source'])
    _, audit = verified(*last['source'])
    locked, log = verified(*audit['source'])
    _, info = verified(*log['source'])
    _, oracle = verified(*info['source'])
    src, meta = verified(*oracle['source'])
    t, unit, bank, latest = inputs(*meta['source'])
    results = {}
    for label in FOLDS:
        rows, q = panel(bank, latest, label)
        for seed in SEEDS:
            key = f'{label}{seed}'
            m, choices = load(src, key), load(locked, key)
            record = {}
            for arm in ('forced', 'positive', 'eligible', 'control', 'policy'):
                moves = tuple(choices[arm])
                useful, ledger = bins(m, moves)
                ref = audit['stats'][key][arm]
                check(ledger['free']['count'] == ref['hit']
                      and sum(a['visits'] for a in ledger.values()) == ref['extra']
                      and abs(sum(a['gain'] for a in ledger.values()) / len(rows)
                              - ref['isolated']) < EPS, 'Unbalanced attribution')
                record[arm] = ledger
                if arm in ('forced', 'control'):
                    # This subset uses held labels. It is not a serving rule.
                    result, _ = joint(rows, q, t, seed, unit, m, subset(moves, useful))
                    record[arm + '_oracle'] = result
            results[key] = record
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
