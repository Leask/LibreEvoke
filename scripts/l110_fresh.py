"""New-to-L1.9 ESCI panel; no relevance column during encoding."""

from collections import defaultdict
from contextlib import chdir
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

import l19_context
from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l13_data import GAINS, group
from l14_data import US, inputs, raw
from l15_slates import DATA, OLD, OUT
from l19_context import CHUNK, SPEC, encode

COUNT = 2048


def select(rows, exclude):
    groups = {}
    for qid, text in sorted(rows.items()):
        key = group(text)
        if key not in exclude:
            groups.setdefault(key, qid)
    ids = np.array([groups[k] for k in sorted(groups)])
    chosen = np.random.default_rng(11001).permutation(ids)[:COUNT]
    check(len(chosen) == COUNT, 'Not enough new queries')
    return chosen.tolist()


def sample():
    with chdir(OLD):
        old = inputs()
        table = pq.read_table(raw('examples'), filters=US,
                              columns=['query_id', 'query', 'product_id', 'split'])
        rows, members = {}, defaultdict(set)
        exclude = {group(text) for text in old['q']}
        train = set()
        for qid, text, pid, split in zip(*(a.to_pylist() for a in table.columns), strict=True):
            if split == 'test':
                check(rows.setdefault(qid, text) == text, 'Multiple queries')
                members[qid].add(pid)
            else:
                train.add(text)
        exclude.update(map(group, train))
        ids = select(rows, exclude)
        pids = sorted(set().union(*(members[q] for q in ids)))
        products = pq.read_table(raw('products'), filters=US[:1],
                                 columns=['product_id', 'product_title'])
        wanted = set(pids)
        titles = {}
        for pid, text in zip(*(a.to_pylist() for a in products.columns), strict=True):
            if pid in wanted:
                check(pid not in titles, 'Repeated product')
                titles[pid] = (text or '')[:500]
    check(len(titles) == len(pids), 'Missing products')
    return dict(qid=ids, pids=pids, query=[rows[i] for i in ids], document=[titles[p] for p in pids],
                overlap=len(wanted.intersection(old['pids'])))


def fingerprint(db):
    return hashlib.sha256(json.dumps(db, sort_keys=True).encode()).hexdigest()


def judgments(db):
    check((OUT / 'lock.json').is_file(), 'Lock before labels')
    with chdir(OLD):
        tab = pq.read_table(raw('examples'), columns=['query_id', 'product_id', 'esci_label'],
                            filters=US + [('split', '=', 'test'), ('query_id', 'in', db['qid'])])
    index = {k: i for i, k in enumerate(db['pids'])}
    labels = defaultdict(dict)
    for q, p, y in zip(*(a.to_pylist() for a in tab.columns), strict=True):
        check(index[p] not in labels[q], 'Duplicate grade')
        labels[q][index[p]] = GAINS[y]
    check(set(labels) == set(db['qid']), 'Missing queries')
    return [labels[q] for q in db['qid']]


def prepare():
    idle()
    torch.set_num_threads(1)
    check(not (OUT / 'fresh.json').exists(), 'Already prepared')
    db = sample()
    print('Fresh', len(db['query']), len(db['pids']), 'shared documents', db['overlap'])
    idle()
    model, tok = load_model()
    projection = torch.from_numpy(np.random.default_rng(1901).standard_normal((768, 48)).astype('f')).cuda()
    files = {}
    for role in ('query', 'document'):
        for a in range(0, len(db[role]), CHUNK):
            key = f'fresh-{role}-{a:06}'
            path = DATA / (key + '.npz')
            check(not path.exists(), 'Shard exists')
            data = encode(db[role][a:a + CHUNK], role, model, tok, projection)
            np.savez(path, **data)
            files[path.name] = dict(sha=digest(path), code=digest(Path(l19_context.__file__)))
            if a % 16384 == 0:
                print(key)
    bind(OUT / 'fresh.json', dict(files=files, model=SPEC['sha256'], driver=digest(Path(__file__)),
                                  catalog=fingerprint(db), overlap=db['overlap']))


if __name__ == '__main__':
    prepare()
