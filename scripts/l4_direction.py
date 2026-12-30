"""TRAIN-only ARCT inventory for directional reason retrieval."""

from collections import defaultdict
import csv
import hashlib
from io import StringIO
from pathlib import Path
import sys

from l4_run import check, save, sha
from l4_wikiqa import Groups, digest, normalized


REV = '929f5847487e28036e60803f72e26a82c638db43'
URL = f'https://raw.githubusercontent.com/UKPLab/argument-reasoning-comprehension-task/{REV}/'
TRAIN = 'mturk/annotation-task/data/exported-SemEval2018-train-dev-test/train-full.txt'
FILES = {
    'LICENSE': (11357, '8dada3edaf50dbc082c9a125058f25def75e625a'),
    'NOTICE.txt': (577, '34399e4a9e553b8d0bddf518e7f5bec2dcb481ec'),
    TRAIN: (488068, 'b309a168225cf670f595aae82749c43f5547766a'),
}


def fetch(folder):
    import requests

    for name, (size, pin) in FILES.items():
        with requests.get(URL + name, timeout=30, allow_redirects=False, stream=True) as r:
            check(r.status_code == 200, 'HTTP ' + str(r.status_code))
            raw = r.raw.read(size + 1, decode_content=True)
        check(len(raw) == size and hashlib.sha1(
            f'blob {size}\0'.encode() + raw).hexdigest() == pin, 'Source changed')
        with (folder / Path(name).name).open('xb') as stream:
            stream.write(raw)


def records(path):
    rows = csv.reader(StringIO(path.read_text(encoding='utf-8-sig')),
                      delimiter='\t', quoting=csv.QUOTE_NONE, strict=True)
    header = next(rows)
    check(header[4:7] == ['reason', 'claim', 'debateTitle'], 'Schema')
    for row in rows:
        check(len(row) == 8 and row[3] in ('0', '1'), 'Format')
        yield row[0].split('_')[0], *[s.strip() for s in row[4:7]]


def inventory(rows):
    docs, by_title = [], defaultdict(lambda: defaultdict(list))
    for origin, reason, claim, title in rows:
        k, s, t = map(normalized, (reason, claim, title))
        check(origin and k and s and t, 'Incomplete record')
        by_title[t][s].append(len(docs))
        docs.append(dict(origin=origin, text=reason, claim=claim, title=title))
    groups = Groups(sorted(by_title))
    for r in docs:
        t = normalized(r['title'])
        groups.link(t, 'origin', r['origin'])
        for field in ('title', 'claim', 'text'):
            groups.link(t, 'text', r[field], near=True)

    eligible = {}
    conflicts = both = enough = 0
    for t, sides in sorted(by_title.items()):
        if len(sides) != 2:
            continue
        both += 1
        pair = [sides[k] for k in sorted(sides)]
        def keys(i):
            row = docs[i]
            return {('source', row['origin']), ('text', normalized(row['text']))}

        if set().union(*(keys(i) for i in pair[0])).intersection(
                set().union(*(keys(j) for j in pair[1]))):
            conflicts += 1
            continue
        def distinct(i, j):
            a, b = [set(normalized(docs[u]['text']).split()) for u in (i, j)]
            return not keys(i) & keys(j) and 5 * len(a & b) < 4 * len(a | b)

        if all(any(distinct(i, j) for i in side for j in side) for side in pair):
            eligible.setdefault(groups.root(t), pair)
            enough += 1
    roots = sorted(eligible, key=lambda r: digest('L49:' + r))
    for row in docs:
        row['group'] = groups.root(normalized(row['title']))
    return docs, [eligible[k] for k in roots[:48]], dict(
        total=len(docs), titles=len(by_title), sources=len({r['origin'] for r in docs}),
        dual=both, conflicts=conflicts, sufficient=enough, groups=len(roots),
        admitted=len(roots) >= 48)


def main(out):
    fetch(out)
    _, _, info = inventory(records(out / 'train-full.txt'))
    save(out / 'summary.json', dict(info, sha=sha(out / 'train-full.txt')))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
