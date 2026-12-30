"""Select intact training families with two human-labeled perspectives per side."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from urllib.request import urlopen

from l4_run import check, save, sha
from l4_wikiqa import Groups, digest, normalized


REV = '721184de6ed05314fba04c6b706863fff4a5b647'
UPSTREAM = 'b42c27b85f20f2a35c0a0895698fa242ccf160ab'
BASE = f'https://huggingface.co/datasets/tasksource/perspectrum/resolve/{REV}/'
TRAIN = 'data/train-00000-of-00001.parquet'
SHA = '4d9e15c2f80db416e3aed9ad35ab271804ea914c6da20d8dc939e5554590c2c6'
SIDES = ('SUPPORT', 'UNDERMINE')


def acquire(out):
    for url, name, size, pin in [
        (BASE + 'provenance.json', 'provenance.json', 1051,
         '2dcae13afd319738a1347ffd997b49309d07c9b7'),
        (BASE + 'README.md', 'README.md', 1445, 'aae0f4f093592a942cc829396858f9edbb9cad78'),
        (f'https://raw.githubusercontent.com/CogComp/perspectrum/{UPSTREAM}/data/dataset/license.txt',
         'license.txt', 20558, 'e9bb06176dfdb276e9a4e8c24e5d983489fdf35e'),
        (BASE + TRAIN, 'train.parquet', 276796, SHA),
    ]:
        with urlopen(url, timeout=25) as f:
            raw = f.read(size + 1)
        got = (hashlib.sha256(raw).hexdigest() if len(pin) == 64 else
               hashlib.sha1(f'blob {size}\0'.encode() + raw).hexdigest())
        check(len(raw) == size and got == pin, 'Source changed: ' + name)
        with (out / name).open('xb') as f:
            f.write(raw)
    prov = json.loads((out / 'provenance.json').read_text())
    check(prov['revision'] == UPSTREAM and prov['license'] == 'cc-by-sa-4.0'
          and prov['split_policy'] == 'native claim partitions', 'Source lineage')


def distinct(a, b):
    x, y = set(a[0].split()), set(b[0].split())
    return a[1].isdisjoint(b[1]) and 5 * len(x & y) < 4 * len(x | y)


def panel(records):
    claims, library, origin = {}, {}, {}
    by_claim = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for r in records:
        meta = json.loads(r['metadata'])
        cid, pid = str(meta['claim_id']), str(meta['perspective_id'])
        ids = list(map(str, meta['native_cluster']))
        text, query = r['sentence2'].strip(), r['sentence1'].strip()
        label, key = r['labels'], normalized(text)
        check(key and normalized(query) and label in SIDES and ids[0] == pid
              and claims.setdefault(cid, query) == query and sum(meta['votes']) > 0,
              'Source metadata')
        counts[label] += 1
        library.setdefault(key, text)
        origin.setdefault(key, cid)
        by_claim[cid][label].append((key, set(ids)))

    groups = Groups(sorted(claims))
    for cid, text in claims.items():
        groups.link(cid, 'text', text, near=True)
        for side in SIDES:
            for key, ids in by_claim[cid][side]:
                groups.link(cid, 'text', key, near=True)
                for pid in sorted(ids):
                    groups.link(cid, 'id', pid)

    keys = sorted(library, key=digest)
    docs = [dict(text=library[k], group=groups.root(origin[k])) for k in keys]
    index = {k: i for i, k in enumerate(keys)}
    eligible = {}
    conflicts = 0
    for cid in sorted(claims, key=lambda c: digest('L410:claim:' + c)):
        sides = [by_claim[cid][name] for name in SIDES]
        a, b = [sorted({index[k] for k, _ in side}) for side in sides]
        if set(a).intersection(b) or (set().union(*(x[1] for x in sides[0])) &
                                     set().union(*(x[1] for x in sides[1]))):
            conflicts += 1
            continue
        if not all(any(distinct(u, v) for u, v in combinations(side, 2)) for side in sides):
            continue
        root = groups.root(cid)
        eligible.setdefault(root, dict(group=root, claim=claims[cid], sides=[a, b]))
    roots = sorted(eligible, key=lambda r: digest('L410:group:' + r))
    n, fit = (80, 48) if len(roots) >= 80 else (48, 32)
    selected = [dict(eligible[r], dev=i >= fit) for i, r in enumerate(roots[:n])]
    for row in selected:
        check(all(docs[i]['group'] == row['group'] for s in row['sides'] for i in s),
              'Cross-family annotation')
    summary = dict(claims=len(claims), docs=len(docs), groups=len(set(map(groups.root, claims))),
                   eligible=len(roots), conflicts=conflicts, counts=counts, admitted=len(roots) >= n)
    if summary['admitted']:
        for flag, split in enumerate(('fit', 'dev')):
            rows = [r for r in selected if r['dev'] == flag]
            summary[split] = dict(groups=len(rows), pairs=sum(len(r['sides'][0]) *
                                  len(r['sides'][1]) for r in rows),
                                  labels=sum(len(s) for r in rows for s in r['sides']))
    return docs, selected, summary


def main(out):
    sys.path.insert(0, str(Path.home() / 'Working/LibEvoke/L1/cache/exposure-deps'))
    import pyarrow.parquet as pq

    acquire(out)
    docs, rows, info = panel(pq.read_table(out / 'train.parquet', use_threads=False).to_pylist())
    check(info['counts'] == dict(SUPPORT=1497, UNDERMINE=1442), 'Label counts')
    if info['admitted']:
        save(out / 'docs.json', docs)
        save(out / 'claims.json', rows)
    save(out / 'summary.json', dict(info, source=sha(out / 'train.parquet')))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
