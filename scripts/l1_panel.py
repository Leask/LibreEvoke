"""Post hoc representativeness check. Never change the selected coefficient."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from l1_encode import digest, write_json
from l1_rank import (DOMAINS, N, comparison, encoded, lexical, normalize, panels,
                     ranked, read, require, score)


def blocks(questions, calibration):
    # 4,096 - 32 = 4,064 independent-of-panel fit rows per domain.
    selected = set(calibration)
    order = []
    for domain in DOMAINS:
        ids = [i for i, q in enumerate(questions) if q['split'] == 'fit'
               and q['subset'] == domain and i not in selected]
        require(len(ids) == 4064, 'non-panel split mismatch')
        ids.sort(key=lambda i: hashlib.sha256(
            ('L1.0/non-panel/v1/' + questions[i]['query_id']).encode()).digest())
        order.append(ids)
    groups = np.array(order).reshape(len(DOMAINS), 127, 32).transpose(1, 0, 2)
    return groups.reshape(127, -1).tolist()


def sealed_fit(prefix, path, fit):
    parent = path.parent
    identity = read(parent / 'identity.json')
    require(path.name == 'fit.json' and parent.parent.name == 'sparseup'
            and parent.name == identity['profile'] == 'full'
            and identity['encoder'] == digest(prefix / 'complete.json')
            and digest(path) == read(parent / 'complete.json')['fit_sha256'],
            'wrong SPARSEUP full panel')
    config = read(path)
    require(config['ids'] == fit and config['alpha'] == .1, 'sealed selection')
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('input', 'prefix', 'fit', 'output'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), 'new output only')
    questions, fit, validation = panels(args.input)
    config = sealed_fit(args.prefix, args.fit, fit)
    groups = blocks(questions, fit)
    indices = [i for group in groups for i in group]
    require(len(set(indices)) == 16256 and
            not set(indices).intersection(fit + validation), 'split leak')
    sd = encoded(args.prefix, 'document', N, 'sparseup').tocsc()
    sq = encoded(args.prefix, 'query', len(questions), 'sparseup')
    ld, lq = lexical(args.input)
    before, after, deltas = [], [], []
    for n, group in enumerate(groups):
        gains = []
        for i in group:
            sem, _ = score(sd, sq[i])
            lex, _ = score(ld, lq[i])
            gold = questions[i]['positives']
            raw = ranked(sem, gold)
            mixed = ranked(.9 * normalize(sem) + .1 * normalize(lex), gold)
            gains.append(mixed['ndcg10'] - raw['ndcg10'])
            for arm, record in ((before, raw), (after, mixed)):
                arm.append({k: record[k] for k in ('ndcg10', 'recall100')})
        deltas.append(float(np.mean(gains)))
        if n % 10 == 0:
            print('completed panels', n + 1, flush=True)
    original = config['grid'][1][0] - config['grid'][0][0]
    shift = np.array([a['ndcg10'] - b['ndcg10'] for a, b in zip(after, before)])
    domain = np.asarray([questions[i]['subset'] for i in indices])
    report = dict(
        source=digest(Path(__file__)), fit_sha256=digest(args.fit),
        original_gain=original, panels=len(groups),
        positive_panels=sum(v > 0 for v in deltas),
        as_good_as_original=sum(v >= original for v in deltas),
        panel_deltas=deltas, alpha=.1, selected_new_alpha=False,
        matched=comparison(before, after, questions, indices),
        by_domain={d: float(shift[domain == d].mean()) for d in DOMAINS},
        fit_only=True, validation_scored=False, locked_test=False)
    write_json(args.output, report)


if __name__ == '__main__':
    main()
