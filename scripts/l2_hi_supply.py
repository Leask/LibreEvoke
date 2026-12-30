"""Pinned MIRACL Hindi TRAIN only. Reject contamination before encoding."""

from collections import defaultdict
import gzip
import hashlib
import json
import re
import urllib.request

import numpy as np

from l1_encode import check, digest
from l2_bn_supply import load as bengali
from l2_depth_extract import LEXICAL, PANEL
from l2_evidence_supply import norm
from l2_fiqa_run import CODE, ROOT, parent, run
from l2_hi_freeze import ALPHA, SOURCE_PASS, STAGE, eligible
from l2_shape import partition
from l2_sw_supply import CORPUS, aliases
from l2_teacher_panel import SOURCE, offline

FIT = '5092abef2534bc76fadec50cbe7b63643e4d4b6cbcc8db3c94fc8b4edc81f7ea'
SUPPLY = 'L2.76b-Hindi-TRAIN'
BASE = 'miracl/resolve/5be20db9509754dadad47689368639fcec739c00/miracl-v1.0-hi/'
FILES = {
    'topics.tsv': (BASE + 'topics/topics.miracl-v1.0-hi-train.tsv', 169941,
                   'd866b5a8175a450e24f92e938588bf67431337c4'),
    'qrels.tsv': (BASE + 'qrels/qrels.miracl-v1.0-hi-train.tsv', 266412,
                  'ae80f84a92a70b7f49c8ff69593f91aa779687d5'),
    'docs-0.jsonl.gz': (CORPUS + 'miracl-corpus-v1.0-hi/docs-0.jsonl.gz', 95650487,
                        '20035ebba59ff53859c10ac386306159249e2e4f1e449e1c796c399ac77745ef'),
    'docs-1.jsonl.gz': (CORPUS + 'miracl-corpus-v1.0-hi/docs-1.jsonl.gz', 1161610,
                        'f1446e533bcdde51ecb094ee031d1e74a6b9c3b92bf2321f7c27c5088d92974a'),
}


def verified(job, stage, pin=None):
    key = pin or digest(ROOT / 'results' / job / 'receipt.json')
    folder, record = parent(job, key)
    check(record['stage'] == stage and record['run'] == job, 'Identity')
    for k, h in record['code'].items():
        check(digest(CODE / k) == h, 'Code drift: ' + k)
    return folder, record, key


def frozen():
    folder, fit, _ = verified('h7601', STAGE, FIT)
    check(fit['parent'] == SOURCE_PASS and fit['summary']['ready'] and eligible(fit['fits']), 'No clearance')
    _, lex = parent('j6613', LEXICAL)
    check(fit['alpha'] == ALPHA == lex['summary']['alpha'], 'Calibration drift')
    return folder


def fetch(out, name):
    path, length, oid = FILES[name]
    h = hashlib.sha256()
    if name.endswith('.tsv'):
        h = hashlib.sha1(f'blob {length}\0'.encode(), usedforsecurity=False)
    url = 'https://huggingface.co/datasets/miracl/' + path
    try:
        with urllib.request.urlopen(url, timeout=90) as src, (out / name).open('xb') as dest:
            check(src.url.startswith('https://') and src.status == 200, 'Origin')
            while block := src.read(1024 ** 2):
                check(dest.tell() + len(block) <= length, 'Input size')
                h.update(block)
                dest.write(block)
            check(dest.tell() == length and h.hexdigest() == oid, 'Identity')
    except OSError as exc:
        raise RuntimeError(f'Input error: {name} {type(exc).__name__}') from None
    return digest(out / name)


def parse(topics, corpus, qrels):
    questions, docs, labels = {}, {}, defaultdict(dict)
    for row in topics:
        key, question = row.rstrip('\r\n').split('\t', 1)
        check(key and key not in questions and norm(question), 'Topic')
        questions[key] = question.strip()
    size = 0
    for line in corpus:
        size += len(line)
        check(size <= 1024 ** 3, 'Expansion limit')
        record = json.loads(line)
        key = record['docid']
        check(key not in docs and re.fullmatch(r'\d+#\d+', key), 'Passage')
        docs[key] = record['title'], record['text']
    for row in qrels:
        query, _, doc, grade = row.split()
        check(query in questions and doc in docs and grade in ('0', '1') and doc not in labels[query], 'Label')
        labels[query][doc] = int(grade)
    return questions, docs, labels


def load(root):
    def blocks():
        for i in (0, 1):
            with gzip.open(root / f'docs-{i}.jsonl.gz', 'rb') as file:
                yield from file

    with (root / 'topics.tsv').open(encoding='utf8') as topics, (root / 'qrels.tsv').open(encoding='utf8') as qrels:
        data = parse(topics, blocks(), qrels)
    check(tuple(map(len, data[:2])) == (1169, 506264), 'Public sizes')
    check(sum(map(len, data[2].values())) == 11668, 'Public judgments')
    return data


def keys(questions, docs, labels):
    result = []
    for i, text in questions.items():
        row = {('question', norm(text))}
        for doc in labels.get(i, {}):
            row.update(aliases(doc, docs))
        result.append(row)
    return result


def overlap(left, right):
    common = left.intersection(right)
    return {kind: sum(k == kind for k, _ in common) for kind in ('question', 'title', 'body')}


def audit(questions, docs, labels):
    root, _ = parent('j6611', SOURCE)
    texts, passages, _ = bengali(root)
    fit = json.loads((root / 'roles.json').read_bytes())['sets']['fit']
    original = {('question', norm(texts[i])) for i in fit}
    p, _ = parent('t7013', PANEL)
    ids = list(passages)
    with np.load(p / 'panel.npz', allow_pickle=False) as z:
        check(len(fit) == 979 and len(z['docid']) == 3530, 'Source scope')
        for k in z['docid']:
            original.update(aliases(ids[k], passages))
    incidences = keys(questions, docs, labels)
    counts = overlap(original, set().union(*incidences))
    _, g = partition(incidences)
    ready = counts['question'] == counts['body'] == 0 and len(set(g)) >= 30
    return dict(overlap=counts, ready=ready, groups=len(set(g)), largest=int(np.bincount(g).max()),
                questions=len(questions), documents=len(docs), judged=sum(map(len, labels.values())),
                no_positive=sum(not any(labels.get(i, {}).values()) for i in questions))


def experiment(out):
    frozen()
    files = {}
    for k in FILES:
        files[k] = fetch(out, k)
        print('Verified file', k, flush=True)
    return dict(parent=FIT, files=files, origins=FILES, summary=audit(*load(out)))


if __name__ == '__main__':
    offline()
    run(SUPPLY, experiment)
