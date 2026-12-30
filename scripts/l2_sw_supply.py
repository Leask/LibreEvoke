"""MIRACL Swahili TRAIN: identity and supervised opposition, not model scores."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import re
import urllib.request

from l1_encode import check, digest
from l2_evidence_supply import norm
from l2_fiqa import sha
from l2_fiqa_run import run, save

SET = 'miracl/resolve/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-sw/'
CORPUS = 'miracl-corpus/resolve/d921ec7e349ce0d28daf30b2da9da5ee698bef0d/'
FILES = {
    'topics.tsv': (SET + 'topics/topics.miracl-v1.0-sw-train.tsv', 84980,
                   '7bd11f31e51d4378c8b7f1ab81d78029c552fcd5'),
    'qrels.tsv': (SET + 'qrels/qrels.miracl-v1.0-sw-train.tsv', 166752,
                  'c078bf2f22913e88d207f711cecf0d32abe80586'),
    'docs.jsonl.gz': (CORPUS + 'miracl-corpus-v1.0-sw/docs-0.jsonl.gz', 10199394,
                      '1a604a6571cd74061ba2778082bfff7eddc734c9076e11c5bad04125a39fd246'),
}


def fetch(out, name):
    path, size, identity = FILES[name]
    url = 'https://huggingface.co/datasets/miracl/' + path
    try:
        with urllib.request.urlopen(url, timeout=60) as src:
            check(src.url.startswith('https://') and src.status == 200, 'Origin')
            raw = src.read(size + 1)
    except OSError as exc:
        raise RuntimeError(f'Source transfer failed: {name} {type(exc).__name__}') from None
    check(len(raw) == size, 'File length')
    if name.endswith('.tsv'):
        git = f'blob {size}\0'.encode() + raw
        actual = hashlib.sha1(git, usedforsecurity=False).hexdigest()
    else:
        actual = hashlib.sha256(raw).hexdigest()
    check(actual == identity, 'Source identity')
    with (out / name).open('xb') as dst:
        dst.write(raw)
    return digest(out / name)


def load(root):
    topics, docs, labels = {}, {}, defaultdict(dict)
    with (root / 'topics.tsv').open(encoding='utf8') as src:
        for line in src:
            i, text = line.rstrip('\r\n').split('\t', 1)
            check(i not in topics and norm(text), 'Topic')
            topics[i] = text
    size = 0
    with gzip.open(root / 'docs.jsonl.gz', 'rb') as src:
        for line in src:
            size += len(line)
            check(size <= 256 * 1024 ** 2, 'Expansion limit')
            row = json.loads(line)
            key = row['docid']
            check(key not in docs and re.fullmatch(r'\d+#\d+', key), 'Passage')
            docs[key] = row['title'], row['text']
    with (root / 'qrels.tsv').open(encoding='utf8') as src:
        for line in src:
            i, _, k, grade = line.split()
            check(i in topics and k in docs and grade in ('0', '1') and k not in labels[i], 'Judgment')
            labels[i][k] = int(grade)
    check(len(docs) == 131924 and len(topics) == 1901, 'Published size')
    check(sum(map(len, labels.values())) == 9359, 'Judgment count')
    return topics, docs, labels


def article(key):
    return key.split('#', 1)[0]


def aliases(key, docs):
    title, body = docs[key]
    keys = {('page', article(key))}
    for kind, text in [('title', title), ('body', body)]:
        if norm(text):
            keys.add((kind, norm(text)))
    return keys


def split(topics, docs, labels):
    grouped = defaultdict(list)
    for i, question in topics.items():
        grouped[norm(question)].append(i)
    order = sorted(grouped, key=lambda x: sha('26501/' + x))
    n = len(order)
    points = (0, n * 3 // 5, n * 4 // 5, n)
    sets, sizes = {}, {}
    for role, a, b in zip(('fit', 'readout', 'unused'), points[:-1], points[1:], strict=True):
        sizes[role] = b - a
        sets[role] = [i for t in order[a:b] for i in sorted(grouped[t])]
    blocked = set()
    for i in sets['readout'] + sets['unused']:
        for key in labels.get(i, {}):
            blocked.update(aliases(key, docs))
    kept = {i: [k for k in labels.get(i, {}) if not blocked.intersection(aliases(k, docs))]
            for i in sets['fit']}
    return dict(sets=sets, groups=sizes, keep=kept)


def inventory(roles, labels):
    counts = Counter()
    for i, keys in roles['keep'].items():
        group = labels.get(i, {})
        yes = [k for k in keys if group[k]]
        no = [k for k in keys if not group[k]]
        roots = {article(k) for k in yes}
        cross = [k for k in no if article(k) not in roots]
        counts['kept'] += len(keys)
        counts['removed'] += len(group) - len(keys)
        counts['positives'] += len(yes)
        counts['negatives'] += len(no)
        counts['missing'] += int(not group)
        counts['lost'] += int(set(group.values()) == {0, 1} and not (yes and no))
        counts['unusable'] += int(not (yes and no))
        counts['both'] += int(bool(yes and no))
        counts['outside'] += int(bool(yes and cross))
        counts['pairs'] += len(yes) * len(no)
        counts['outside_pairs'] += len(yes) * len(cross)
    ready = counts['both'] >= 512 and counts['outside'] >= 384 and roles['groups']['readout'] >= 320
    return dict(**counts, ready=ready)


def experiment(out):
    files = {}
    for name in FILES:
        files[name] = fetch(out, name)
        print('Pinned', name, flush=True)
    topics, docs, labels = load(out)
    roles = split(topics, docs, labels)
    files['roles.json'] = save(out / 'roles.json', roles)
    return dict(files=files, origins=FILES, passages=len(docs), groups=roles['groups'],
                queries={k: len(v) for k, v in roles['sets'].items()}, summary=inventory(roles, labels))


if __name__ == '__main__':
    run('L2.65a-article-supervision', experiment)
