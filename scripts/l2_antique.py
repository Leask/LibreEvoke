"""Acquire and isolate an explicit-judgment research corpus, TRAIN only."""

from collections import Counter, defaultdict
import hashlib
import re
import urllib.request

from l1_encode import check, digest
from l2_evidence_supply import norm
from l2_fiqa import sha
from l2_fiqa_run import run, save

BASE = 'https://ciir.cs.umass.edu/downloads/Antique/'
DOC = 'antique-collection.txt'
QUERY = 'antique-train-queries.txt'
LABEL = 'antique-train.qrel'
PUBLISHED = {
    QUERY: (136512, '7684bd977d2682177b559d8da714f45a'),
    LABEL: (625622, 'bac76531a3313a2d1debf5f1602d88ab'),
    DOC: (93608031, '684f7015aff377062a758e478476aac8'),
}


def fetch(root, name):
    size, expected = PUBLISHED[name]
    path = root / name
    md = hashlib.md5(usedforsecurity=False)
    with urllib.request.urlopen(BASE + name, timeout=60) as response, path.open('xb') as target:
        check(response.url == BASE + name and response.status == 200, 'Origin')
        while chunk := response.read(1024 * 512):
            check(target.tell() + len(chunk) <= size, 'Length')
            target.write(chunk)
            md.update(chunk)
        check(target.tell() == size and md.hexdigest() == expected, 'Source pin')
    return digest(path)


def texts(path):
    data = {}
    with path.open(encoding='utf8') as src:
        for line in src:
            key, text = line.rstrip('\r\n').split('\t', 1)
            check(key not in data, 'Duplicate identifier')
            data[key] = text.strip()
    return data


def edges(path, qs, docs):
    seen = set()
    with path.open(encoding='utf8') as src:
        for line in src:
            i, origin, k, value = line.split()
            check(i in qs and k in docs and origin in ('Q0', 'U0', 'E0'), 'Edge')
            check(1 <= int(value) <= 4 and (i, k) not in seen, 'Judgment')
            seen.add((i, k))
            yield i, k, origin, int(value)


def thread(k):
    return k.split('_', 1)[0]


def split(qs, docs, pairs):
    grouped = defaultdict(list)
    for i, text in qs.items():
        check(norm(text), 'Empty question')
        grouped[norm(text)].append(i)
    order = sorted(grouped, key=lambda x: sha('26401/' + x))
    n = len(order)
    cuts = (0, 3 * n // 5, 4 * n // 5, n)
    names = ('fit', 'readout', 'unused')
    sets = {}
    sizes = {}
    for name, a, b in zip(names, cuts[:-1], cuts[1:], strict=True):
        sizes[name] = b - a
        sets[name] = [i for x in order[a:b] for i in sorted(grouped[x])]
    fit = set(sets['fit'])
    other = set(qs) - fit
    seen = {k for i, k in pairs if i in other}
    blocked = other | {thread(k) for k in seen}
    blocked_text = {norm(docs[k]) for k in seen}
    kept = defaultdict(list)
    for i, k in pairs:
        if i in fit and k not in seen and thread(k) not in blocked and norm(docs[k]) not in blocked_text:
            kept[i].append(k)
    return dict(sets=sets, groups=sizes, keep=dict(kept))


def inventory(roles, rows):
    retained = {(i, k) for i, keys in roles['keep'].items() for k in keys}
    fit = set(roles['sets']['fit'])
    labels = defaultdict(list)
    hist = Counter()
    removed = 0
    for i, k, origin, grade in rows:
        if i not in fit:
            continue
        if (i, k) not in retained:
            removed += 1
            continue
        labels[i].append((thread(k), grade))
        hist[f'{origin}:{grade}'] += 1
    stats = Counter()
    for i in fit:
        values = [v for _, v in labels[i]]
        own = [v for k, v in labels[i] if k == i]
        stats['strict'] += int(len(set(values)) > 1)
        stats['strict_pairs'] += sum(x > y for x in values for y in values)
        stats['binary'] += int(bool(values) and min(values) <= 2 < max(values))
        stats['own'] += int(bool(own) and min(own) <= 2 < max(own))
        stats['own_pairs'] += sum(x >= 3 > y for x in own for y in own)
        stats['other'] += len(values) - len(own)
    ready = stats['binary'] >= 512 and stats['own'] >= 256 and roles['groups']['readout'] >= 384
    return dict(summary=dict(ready=ready, retained=len(retained), removed=removed, **stats),
                origins=dict(hist), groups=roles['groups'], sizes={k: len(v) for k, v in roles['sets'].items()})


def experiment(out):
    files = {}
    for name in PUBLISHED:
        files[name] = fetch(out, name)
        print('Verified source', name, flush=True)
    qs, docs = texts(out / QUERY), texts(out / DOC)
    check(len(qs) == 2426 and len(docs) == 403666, 'Source size')
    check(all(re.fullmatch(r'\d+_\d+', k) for k in docs), 'Document ids')
    data = list(edges(out / LABEL, qs, docs))
    check(len(data) == 27422 and set(qs) == {i for i, *_ in data}, 'Training coverage')
    roles = split(qs, docs, [(i, k) for i, k, _, _ in data])
    files['roles.json'] = save(out / 'roles.json', roles)
    return dict(files=files, base=BASE, docs=len(docs), empty=sum(not v for v in docs.values()),
                **inventory(roles, data))


if __name__ == '__main__':
    run('L2.64a-judgments', experiment)
