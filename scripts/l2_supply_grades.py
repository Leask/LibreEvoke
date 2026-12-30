"""Read only labels for a locked set of exact US TRAIN memberships."""

from collections import Counter

from l1_encode import check

GRADES = 'ICSE'


def labels(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    wanted = {(q, p) for q, _, _, items in rows for p, _ in items}
    check(len(wanted) == sum(len(r[3]) for r in rows), 'Duplicate pair')
    found = {}
    cols = ['query_id', 'product_id', 'product_locale', 'small_version', 'split']
    data = pq.ParquetFile(path)
    for i in range(data.num_row_groups):
        ids = data.read_row_group(i, columns=cols, use_threads=False)
        positions, pairs = [], []
        offset = 0
        for b in ids.to_batches(max_chunksize=32768):
            values = zip(*(b.column(c).to_pylist() for c in cols), strict=True)
            for j, (q, p, loc, small, split) in enumerate(values, offset):
                if (q, p) not in wanted:
                    continue
                check((loc, small, split) == ('us', 0, 'train'), 'Wrong partition')
                positions.append(j)
                pairs.append((q, p))
            offset += len(b)
        if positions:
            grade = data.read_row_group(i, columns=['esci_label'], use_threads=False)
            selected = grade['esci_label'].take(pa.array(positions)).to_pylist()
            for key, g in zip(pairs, selected, strict=True):
                check(key not in found and g in set(GRADES), 'Duplicate or unknown grade')
                found[key] = g
    check(found.keys() == wanted, 'Missing pair')
    return [''.join(found[q, p] for p, _ in items) for q, _, _, items in rows]


def stats(rows, grades):
    counts = Counter()
    strict, lower, intact = [], 0, 0
    disjoint = 0
    for (_, _, raw, items), s in zip(rows, grades, strict=True):
        n = len(s)
        check(n == len(items) and n > 0 and set(s) <= set(GRADES), 'Alignment')
        c = Counter(s)
        counts.update(c)
        intact += n == raw
        lower += 0 < c['E'] < n
        strict.append((n * n - sum(v * v for v in c.values())) // 2)
        disjoint += min(n // 2, n - max(c.values()))
    total, squares = sum(strict), sum(v * v for v in strict)
    return dict(lists=len(rows), intact=intact, filtered=len(rows) - intact,
                strict_lists=sum(v > 0 for v in strict), strict_pairs=total,
                pair_kish=total * total / squares if squares else 0.,
                disjoint_pairs=disjoint, exact_vs_lower=lower, grades=dict(counts))


def summary(rows, grades):
    check(len(rows) == len(grades) >= 4096, 'Locked roster')
    groups = {'readout': slice(1024), 'train': slice(1024, None)}
    for n in (256, 1024, 2048):
        groups[str(n)] = slice(1024, 1024 + n)
    by = {k: stats(rows[s], grades[s]) for k, s in groups.items()}
    minima = {'readout': 600, 'train': 4096, '256': 150, '1024': 600, '2048': 1200}
    return dict(groups=by, eligible_for_design=all(
        by[k]['strict_lists'] >= n for k, n in minima.items()))
