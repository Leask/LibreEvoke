"""TRAIN-only ArgKP supply and topic-level separation, no modeling."""

import csv
import hashlib
from io import StringIO
from itertools import combinations
from pathlib import Path
import sys

from l4_run import check, save, sha
from l4_wikiqa import Groups, digest, normalized

REV = '2f5e2d5ad5a387fe731da2f00b423ce1d845c5d2'
SOURCE = f'https://raw.githubusercontent.com/Revinace/KPA_2021_shared_task/{REV}/kpm_data/'
BLOBS = {
    'readme.txt': (1273, '5c33cd86b901d79d05de2c82c748a1b34a5b4d2f'),
    'arguments_train.csv': (897005, 'f1be34cd6eb5fe180aca54a915875a86f87b74b8'),
    'key_points_train.csv': (20546, '71734afcd14b970f9acfc7b6f9077f0771a8785f'),
    'labels_train.csv': (411470, '30e90de17f4302a60a42900c3cee788b3fd72a9c'),
}


def retrieve(folder):
    import requests

    for name, (size, blob) in BLOBS.items():
        with requests.get(SOURCE + name, timeout=30, allow_redirects=False,
                          stream=True) as r:
            check(r.status_code == 200, f'HTTP {r.status_code}')
            raw = r.raw.read(size + 1, decode_content=True)
        check(len(raw) == size and hashlib.sha1(
            f'blob {size}\0'.encode() + raw).hexdigest() == blob, 'Source changed')
        with (folder / name).open('xb') as f:
            f.write(raw)


def records(folder, name):
    data = (folder / name).read_text(encoding='utf-8-sig')
    return csv.DictReader(StringIO(data, newline=''), strict=True)


def members(rows, key, field):
    result = {}
    for row in rows:
        ident, text = row[key], row[field].strip()
        topic, stance = normalized(row['topic']), int(row['stance'])
        check(ident and ident not in result and text and topic and
              stance in (-1, 1), 'Invalid member')
        result[ident] = (text, topic, stance)
    return dict(sorted(result.items()))


def inventory(arguments, points, ratings):
    docs = members(arguments, 'arg_id', 'argument')
    queries = members(points, 'key_point_id', 'key_point')
    groups = Groups({topic for _, topic, _ in [*docs.values(), *queries.values()]})
    for text, topic, _ in [*docs.values(), *queries.values()]:
        groups.link(topic, 'topic', topic, near=True)
        groups.link(topic, 'text', text, near=True)
    roots = sorted({groups.root(k) for k in groups.parent},
                   key=lambda x: digest('L42b:' + x))
    dev = set(roots[2::3])
    judgments = {k: {} for k in queries}
    known = {}
    conflicts = 0
    for row in ratings:
        q, d, y = row['key_point_id'], row['arg_id'], int(row['label'])
        check(q in queries and d in docs and d not in judgments[q]
              and y in (0, 1) and queries[q][1:] == docs[d][1:], 'Invalid label')
        key = (normalized(queries[q][0]), normalized(docs[d][0]))
        conflicts += int(known.setdefault(key, y) != y)
        judgments[q][d] = y

    doc_id = {k: i for i, k in enumerate(docs)}
    library = [dict(text=text, group=groups.root(t), dev=groups.root(t) in dev)
               for text, t, _ in docs.values()]
    rows = []
    for k, (text, t, side) in queries.items():
        root = groups.root(t)
        pair = [sorted(doc_id[d] for d, y in judgments[k].items() if y == label)
                for label in (1, 0)]
        rows.append(dict(query=text, group=root, dev=root in dev, topic=t,
                         side=side, positive=pair[0], negative=pair[1]))
    return library, rows, dict(topics=len(groups.parent), groups=len(roots),
                               conflicts=conflicts, queries=len(rows), docs=len(docs))


def switches(rows):
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if a['topic'] != b['topic'] or a['side'] != b['side']:
            continue
        x = sorted(set(a['positive']).intersection(b['negative']))
        y = sorted(set(a['negative']).intersection(b['positive']))
        if x and y:
            yield i, j, x, y


def counts(rows):
    flips = list(switches(rows))
    return dict(questions=len(rows), groups=len({r['group'] for r in rows}),
                solvable=sum(bool(r['positive'] and r['negative']) for r in rows),
                no_positive=sum(not r['positive'] for r in rows),
                high=sum(len(r['positive']) for r in rows),
                low=sum(len(r['negative']) for r in rows),
                switches=len(flips), flip_groups=len({rows[i]['group'] for i, *_ in flips}),
                rectangles=sum(len(x) * len(y) for _, _, x, y in flips))


def read(folder):
    return inventory(*(records(folder, k) for k in BLOBS if k.endswith('.csv')))


def main(out):
    retrieve(out)
    docs, rows, info = read(out)
    check(info['topics'] == 24, 'Topic count')
    for dev, name in enumerate(('fit', 'dev')):
        info[name] = counts([r for r in rows if r['dev'] == dev])
        info[name]['documents'] = sum(r['dev'] == dev for r in docs)
    info['sources'] = {k: sha(out / k) for k in BLOBS}
    save(out / 'summary.json', info)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
