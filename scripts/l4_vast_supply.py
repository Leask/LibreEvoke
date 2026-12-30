"""Count possible opposing human-annotated rivals, without retaining comments."""

from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
from pathlib import Path
import sys

from l4_run import check, save
from l4_wikiqa import Groups, normalized


REV = 'aa69b1f5db38d3ac15d104223ee089ddbd3c6773'
URL = f'https://raw.githubusercontent.com/SahilJ97/Explainable-Stance-Detection/{REV}/'
TRAIN = 'data/VAST_word_importance/processed_annotated_train.csv'


def get(name, size, pin):
    import requests

    with requests.get(URL + name, timeout=30, allow_redirects=False, stream=True) as r:
        check(r.status_code == 200, 'HTTP ' + str(r.status_code))
        raw = r.raw.read(size + 1, decode_content=True)
    check(len(raw) == size and hashlib.sha1(f'blob {size}\0'.encode() + raw).hexdigest() == pin,
          'Source changed')
    return raw


def supply(records):
    labels = Counter()
    available = defaultdict(set)
    empty = 0
    for row in records:
        topic, document = normalized(row['topic']), normalized(row['argument'])
        label = int(row['label'])
        check(topic and document and label in (0, 1), 'Unexpected annotation')
        labels[label] += 1
        if row['weights'].strip() in ('', '[]', 'None'):
            empty += 1
            continue
        available[topic, document].add(label)
    by_topic = defaultdict(lambda: [0, 0])
    topics = sorted({t for t, d in available})
    groups = Groups(topics)
    for t in topics:
        groups.link(t, 'topic', t, near=True)
    conflicts = 0
    for (t, d), grades in sorted(available.items()):
        groups.link(t, 'doc', d, near=True)
        if len(grades) != 1:
            conflicts += 1
            continue
        by_topic[t][next(iter(grades))] += 1
    counts = {}
    for n in (1, 2):
        eligible = [t for t, pair in by_topic.items() if min(pair) >= n]
        counts[str(n)] = dict(topics=len(eligible), groups=len({groups.root(t) for t in eligible}))
    return dict(labels=dict(labels), topics=len(topics), documents=len({d for t, d in available}),
                empty=empty, conflicts=conflicts, counts=counts, necessary=counts['2']['groups'] >= 48)


def main(out):
    notice = get('LICENSE', 1070, 'a0e03597bae47f3d9410ab5ee2c6a5b499d2e590')
    with (out / 'LICENSE').open('xb') as f:
        f.write(notice)
    raw = get(TRAIN, 3361330, '7bf17900607c6b6dfa3be50d71da793fc665cd16')
    result = supply(csv.DictReader(StringIO(raw.decode('utf-8-sig'), newline=''), strict=True))
    save(out / 'summary.json', dict(result, source=hashlib.sha256(raw).hexdigest()))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
