"""Resolve two pinned, family-disjoint historical TRAIN rosters only."""

import numpy as np
import pyarrow.parquet as pq

from l1_encode import check, digest
from l13_data import group
from l2_budget import lexical
from l2_intent import orientation
from l2_probe_run import BUDGET, read
import l2_screen as base

SOURCE = base.OLD / 'privatepairs-v1210'
PARENT = '7a9e9a638877d674c88c51c9feb7926a8263cc18ce2204572a4c89dee7832d09'
B01 = '617fef293f3afc848b78acdeb809cb41a89d7b297aa4bc6106fea3f850b740b6'


def check_ids(seen, ids, questions, products, families):
    for taken, items in zip(seen, (ids, list(map(group, questions)), products, families), strict=True):
        check(len(items) == len(set(items)) and taken.isdisjoint(items), 'Repeated identity')
        taken.update(items)


def market(loc, seen, cfg):
    path = SOURCE / 'results/fit.json'
    check(digest(path) == PARENT and digest(BUDGET / 'receipt.json') == B01, 'Unverified receipt')
    src = read(path)['scores']
    path = SOURCE / 'data' / (loc + '.json')
    check(src['passed'] and digest(path) == src['hashes'][loc], 'Private roster')
    prior = read(path)
    rows = prior['selected']
    n = len(rows)
    check(n == {'jp': 404, 'es': 314}[loc], 'Rows')
    ids = [q for row in rows for q in row[:2]]
    products = [d for row in rows for d in row[2:]]
    fam = [prior['family'][d] for d in products]
    fit_q, fit_d, sizes, _ = base.panel(loc, 1536, cfg)
    fit = read(base.ROSTER / 'data' / (loc + '.json'))['rows'][:1536]
    check_ids(seen, [q for q, _, _ in fit], fit_q, *zip(*(pair for _, _, goods in fit for pair in goods)))
    where = [('product_locale', '=', loc)]
    table = pq.read_table(base.raw('examples'), use_threads=False,
                          columns=['query_id', 'query', 'product_id', 'esci_label'],
                          filters=where + [('split', '=', 'train'), ('query_id', 'in', ids)])
    names, grade = {}, {}
    for q, text, d, y in zip(*table.to_pydict().values(), strict=True):
        check(names.setdefault(q, text) == text and grade.setdefault((q, d), y) == y, 'Contradiction')
    questions = [names[i] for i in ids]
    check_ids(seen, ids, questions, products, fam)
    old = {(q, d): c for q, d, c in prior['grades']}
    for a, b, _, _, *ds in rows:
        for j, d in enumerate(ds):
            q = a if j < 4 else b
            check(old[q, d] == grade[q, d], 'Changed private grade')
    labels = np.asarray([orientation(row, grade) for row in rows], dtype=np.float32)
    table = pq.read_table(base.raw('products'), columns=['product_id', 'product_title'],
                          filters=where + [('product_id', 'in', products)], use_threads=False)
    titles = dict(zip(*table.to_pydict().values(), strict=True))
    check(len(titles) == len(table) == len(products), 'Missing title')
    docs = [[titles[d][:500] for d in row[2:]] for row in rows]
    # Same lexical background as b01, with six judged slots per query.
    used = [d for row in docs for j in (0, 1) for d in row[:2] + row[2 + 4 * j:6 + 4 * j]]
    z = lexical(fit_q + questions, fit_d + used,
                np.r_[sizes, np.full(len(ids), 6)], len(fit_q), loc)
    ref = np.load(BUDGET / (loc + '-lexical.npy'), allow_pickle=False)[:len(fit_d)]
    check(np.array_equal(ref, z[:len(fit_d)]), 'Lexical replay')
    rc = read(BUDGET / 'receipt.json')['markets'][loc]
    c = rc['calibration']
    raw = z[len(fit_d):].reshape(n, 2, 6)
    lex = np.concatenate((raw[:, :, :2], raw[:, :, 2:].reshape(n, 4, 2)), axis=1)
    return dict(qs=questions, docs=docs, labels=labels, lex=lex * c['alpha'] / c['scale']['lexical'],
                scale=c['scale']['matched'], cap=rc['cap'], source=src['hashes'][loc],
                prefix=(fit_q[:32], fit_d[:16]))
