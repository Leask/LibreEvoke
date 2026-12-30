"""Bengali MIRACL TRAIN: new file identities, unchanged article isolation."""

from collections import defaultdict
import gzip
import hashlib
import json
import re
import urllib.request

from l1_encode import check, digest
from l2_evidence_supply import norm
from l2_fiqa_run import run, save
from l2_sw_supply import CORPUS, inventory, split

BASE = 'miracl/resolve/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-bn/'
FILES = {
    'topics.tsv': (BASE + 'topics/topics.miracl-v1.0-bn-train.tsv', 212262,
                   'e8b0fc01a7856bc860e9ca13924c69e8bc4f73e2'),
    'qrels.tsv': (BASE + 'qrels/qrels.miracl-v1.0-bn-train.tsv', 302570,
                  'cd45074f9772128a5db47e49d99dda6150eee0a8'),
    'docs.jsonl.gz': (CORPUS + 'miracl-corpus-v1.0-bn/docs-0.jsonl.gz', 59713182,
                      '7399b221f6dabab5e9ab0eed6107a27091df3807f4684d588357e4c8abbdaef2'),
}


def fetch(root, name):
    path, size, oid = FILES[name]
    url = 'https://huggingface.co/datasets/miracl/' + path
    h = hashlib.sha256()
    if name.endswith('.tsv'):
        h = hashlib.sha1(f'blob {size}\0'.encode(), usedforsecurity=False)
    try:
        with urllib.request.urlopen(url, timeout=90) as src, (root / name).open('xb') as dst:
            check(src.url.startswith('https://') and src.status == 200, 'Origin')
            while block := src.read(2 ** 20):
                check(dst.tell() + len(block) <= size, 'Length')
                dst.write(block)
                h.update(block)
            check(dst.tell() == size and h.hexdigest() == oid, 'File identity')
    except OSError as exc:
        raise RuntimeError(f'Input error: {name} {type(exc).__name__}') from None
    return digest(root / name)


def parse(topics, passages, judgments):
    texts, docs, labels = {}, {}, defaultdict(dict)
    for line in topics:
        i, text = line.rstrip('\r\n').split('\t', 1)
        check(i and i not in texts and norm(text), 'Topic')
        texts[i] = text
    size = 0
    for line in passages:
        size += len(line)
        check(size <= 512 * 1024 ** 2, 'Expansion limit')
        row = json.loads(line)
        key = row['docid']
        check(key not in docs and re.fullmatch(r'\d+#\d+', key), 'Passage')
        docs[key] = row['title'], row['text']
    for line in judgments:
        i, _, k, grade = line.split()
        check(i in texts and k in docs and grade in ('0', '1') and k not in labels[i], 'Judgment')
        labels[i][k] = int(grade)
    return texts, docs, labels


def load(root):
    with (root / 'topics.tsv').open(encoding='utf8') as topics, gzip.open(
            root / 'docs.jsonl.gz', 'rb') as docs, (root / 'qrels.tsv').open(encoding='utf8') as rows:
        data = parse(topics, docs, rows)
    check(tuple(map(len, data[:2])) == (1631, 297265), 'Published counts')
    check(sum(map(len, data[2].values())) == 16754, 'Judgment count')
    return data


def opposition(topics, labels, keep):
    both, outside = [], []
    for i, keys in keep.items():
        y = labels.get(i, {})
        pages = {k.split('#')[0] for k in keys if y[k]}
        others = {k.split('#')[0] for k in keys if not y[k]}
        if pages and others:
            both.append(norm(topics[i]))
            if others - pages:
                outside.append(norm(topics[i]))
    return dict(both=len(both), outside=len(outside), unique_both=len(set(both)), unique_outside=len(set(outside)))


def audit(topics, labels, roles):
    fit = roles['keep']
    before = opposition(topics, labels, {i: labels.get(i, {}) for i in fit})
    after = opposition(topics, labels, fit)
    stats = inventory(roles, labels)
    check(all(stats[k] == after[k] for k in ('both', 'outside')), 'Audit mismatch')
    check(stats['lost'] == before['both'] - after['both'], 'Lost topic count')
    stats['ready'] &= not stats['missing'] and after['unique_both'] >= 512 and after['unique_outside'] >= 384
    return dict(before=before, after=after, summary=stats)


def experiment(out):
    files = {name: fetch(out, name) for name in FILES}
    topics, docs, labels = load(out)
    roles = split(topics, docs, labels)
    files['roles.json'] = save(out / 'roles.json', roles)
    return dict(files=files, origins=FILES, passages=len(docs), groups=roles['groups'],
                queries={k: len(v) for k, v in roles['sets'].items()}, **audit(topics, labels, roles))


if __name__ == '__main__':
    run('L2.66a-article-supervision', experiment)
