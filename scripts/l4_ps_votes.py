"""Post-hoc vote audit. Keep the original TRAIN graph and every original label."""

from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

from l4_perspectrum import SIDES, distinct
from l4_ps_encode import SUPPLY
from l4_run import ROOT, check, save, verify
from l4_wikiqa import normalized


def ballot(row):
    meta = json.loads(row['metadata'])
    votes = meta['votes']
    check(len(votes) == 5 and sum(votes) and all(isinstance(n, int) and n >= 0 for n in votes),
          'Voting schema')
    start = SIDES.index(row['labels']) * 2
    aligned = sum(votes[start:start + 2])
    return aligned, sum(votes), votes[-1]


def audit(records, docs, claims):
    groups = {normalized(d['text']): d['group'] for d in docs}
    used = {c['group'] for c in claims}
    picked = {(c['claim'], d, SIDES[k]): 'dev' if c['dev'] else 'fit'
              for c in claims for k, ids in enumerate(c['sides']) for d in ids}
    lookup = {normalized(d['text']): j for j, d in enumerate(docs)}
    counts = defaultdict(Counter)
    sets = defaultdict(lambda: [[], []])
    for row in records:
        key = normalized(row['sentence2'])
        which = picked.get((row['sentence1'].strip(), lookup[key], row['labels']), 'other')
        a, n, neither = ballot(row)
        tests = dict(original=True, majority=a >= 2 and 2 * a > n, unanimous3=a == n and n >= 3)
        for part in ('all', which):
            counts[part].update({k: int(v) for k, v in tests.items()})
            counts[part].update(no=int(not a), fifth=int(neither == n))
        meta = json.loads(row['metadata'])
        for rule, valid in tests.items():
            if valid:
                sides = sets[rule, groups[key], str(meta['claim_id'])]
                sides[SIDES.index(row['labels'])].append((key, set(map(str, meta['native_cluster']))))
    families = defaultdict(set)
    for (rule, group, _), sides in sets.items():
        if all(any(distinct(x, y) for x, y in combinations(side, 2)) for side in sides):
            families[rule].add(group)
    check(len(families['original']) == 204 and counts['fit']['original'] == 393
          and counts['dev']['original'] == 257, 'Original split')
    return dict(rows=counts, families={k: [len(v), len(v - used)] for k, v in families.items()})


def main(out):
    sys.path.insert(0, str(Path.home() / 'Working/LibEvoke/L1/cache/exposure-deps'))
    import pyarrow.parquet as pq

    src = verify(ROOT / 'runs/j07', SUPPLY)
    table = pq.read_table(src / 'train.parquet', use_threads=False)
    docs, claims = [json.loads((src / f'{k}.json').read_text()) for k in ('docs', 'claims')]
    save(out / 'summary.json', audit(table.to_pylist(), docs, claims))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
