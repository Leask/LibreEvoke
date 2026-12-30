"""Audit original QUEST TRAIN metadata only. No text or ratings in output."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

from l4_run import check, save
from l4_wikiqa import Groups, normalized, stable


REV = 'fc7ca40ba290bf9a9bd346d95f988795054acdfe'
BLOB = 'de6b48df46a65d72aa10997d0841d4b296f38e84'
ETAG = '4c85f5c3d2259ebfc335549f0225c45c'
SIZE = 3462682
VOTES = ('Definitely not relevant', 'Likely not relevant', 'Likely relevant',
         'Definitely relevant')


def nonempty(value):
    if isinstance(value, dict):
        return any(map(nonempty, value.values()))
    if isinstance(value, list):
        return any(map(nonempty, value))
    return isinstance(value, str) and bool(value.strip())


def grade(value):
    votes = value if isinstance(value, list) else [value]
    votes = [VOTES.index(x) if x in VOTES else x for x in votes]
    if not votes or not all(type(x) is int and 0 <= x <= 3 for x in votes):
        return 'unmapped'
    if min(votes) >= 2:
        return 'high'
    return 'low' if max(votes) <= 1 else 'mixed'


def audit(rows):
    totals, categories, types = Counter(), Counter(), Counter()
    vocabulary = Counter()
    groups = Groups(range(len(rows)))
    paired, annotated = [], []
    for i, row in enumerate(rows):
        metadata = row.get('metadata') or {}
        ratings = metadata.get('relevance_ratings') or {}
        evidence = metadata.get('attributions') or {}
        groups.link(i, 'question', row['query'], near=True)
        keys = set(row['docs']) | set(ratings) | set(evidence)
        for title in keys:
            groups.link(i, 'title', title)
        check(isinstance(ratings, dict) and isinstance(evidence, dict), 'Metadata format')
        high, low = set(), set()
        has = set()
        for title, value in ratings.items():
            types[type(value).__name__] += 1
            for token in value if isinstance(value, list) else [value]:
                if token in VOTES:
                    vocabulary[token] += 1
                else:
                    vocabulary['type:' + type(token).__name__] += 1
            g = grade(value)
            categories[g] += 1
            categories['outside_docs'] += int(title not in row['docs'])
            if g == 'high':
                high.add(normalized(title))
                if nonempty(evidence.get(title)):
                    has.add(normalized(title))
            if g == 'low':
                low.add(normalized(title))
        totals['rated'] += int(bool(ratings))
        totals['any_attribution'] += int(nonempty(evidence))
        if high - low and low - high:
            paired.append(i)
            if has - low:
                annotated.append(i)
    return dict(rows=len(rows), groups=len({groups.root(i) for i in range(len(rows))}),
                paired=len(paired), paired_groups=len({groups.root(i) for i in paired}),
                annotated=len(annotated), annotated_groups=len({groups.root(i) for i in annotated}),
                totals=dict(totals), ratings=dict(categories), types=dict(types),
                categories=dict(vocabulary))


def main(out):
    url = f'https://huggingface.co/datasets/cmalaviya/quest/resolve/{REV}/train.jsonl'
    with urlopen(url, timeout=25) as stream:
        data = stream.read(SIZE + 1)
    check(len(data) == SIZE and hashlib.sha1(b'blob %d\0' % SIZE + data).hexdigest() == BLOB
          and hashlib.md5(data, usedforsecurity=False).hexdigest() == ETAG, 'TRAIN identity')
    result = audit([json.loads(line) for line in data.splitlines()])
    packet = dict(sha256=hashlib.sha256(data).hexdigest(), rev=REV, **result)
    save(out / 'summary.json', packet)
    print(stable(packet))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
