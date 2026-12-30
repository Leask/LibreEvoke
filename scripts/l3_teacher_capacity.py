"""Offline, text-only WeMM capacity probe. No model inference, scoring, label selection or GPU."""

import hashlib
import json
import resource
import time

from l3_isolation import load_roots
from l3_supply import require
from l3_supply_run import ROOT, sha
from l3_t2_graph_run import guard
from l3_t2_text import COLLECTION, LENGTH, source
from l3_visibility_pilot import receipt
from l3_visibility_run import query_rows, records


PARENT = '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62'
MODEL = ROOT.parent / 'L1/text-v1/models/9B'
MEDIA = {'<image>', '<video>', '<video_audio>', '<audio>', '<multi_images>'}
Q, M = 258042, 2303643
SHARD, WINDOWS = 512, 16
STAGES = (32, 256, SHARD * WINDOWS)


def starts(n):
    count = n // SHARD
    require(count >= WINDOWS, 'Too few shards')
    return [((2 * i + 1) * count // (2 * WINDOWS)) * SHARD for i in range(WINDOWS)]


def render(text):
    return '\n<|im_start|>user\n' + text.strip() + '<|im_end|>\n<embedding>'


def budget():
    guard()
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 6 * 1024 ** 2, 'RSS')


def collect(stream, roots, offset, n, markers):
    wanted = {j for a in starts(n) for j in range(a, a + SHARD)}
    seen = ({}, {})
    sample = []
    trimmed = unsafe = count = 0
    for i, text in stream:
        require(i == offset + count and count < n, 'Stream order')
        raw = text[:768]
        clean = raw.strip()
        trimmed += raw != clean
        blocked = not clean or ('<' in raw and any(s in raw for s in markers))
        unsafe += blocked
        key = hashlib.sha256(raw.encode()).digest()
        second = key if clean == raw else hashlib.sha256(clean.encode()).digest()
        for keys, digest in zip(seen, (key, second)):
            if keys.setdefault(digest, roots[i]) != roots[i]:
                keys[digest] = -1
        if count in wanted:
            sample.append(None if blocked else raw)
        count += 1
        if count % 100000 == 0:
            budget()
    require(count == n and len(sample) == len(wanted), 'Stream coverage')
    stats = dict(count=count, trimmed=trimmed, unsafe=unsafe, skipped=sample.count(None))
    for name, keys in zip(('prefix', 'stripped'), seen):
        stats[name] = dict(unique=len(keys), split_keys=sum(v < 0 for v in keys.values()))
    return stats, sample


def costs(chars, lengths):
    size = len(chars)
    require(size and size % 4 == 0 and size == len(lengths), 'Batch coverage')
    require(min(chars) > 0 and min(lengths) > 0, 'Length')
    blocks = [range(i, min(i + SHARD, size)) for i in range(0, size, SHARD)]
    report = {}
    for name, keys in [('original', None), ('chars', chars), ('tokens', lengths)]:
        linear, squares = [], []
        for block in blocks:
            order = block if keys is None else sorted(block, key=keys.__getitem__)
            padded = [max(lengths[j] for j in order[i:i + 4]) for i in range(0, len(order), 4)]
            linear.append(4 * sum(padded))
            squares.append(4 * sum(t * t for t in padded))
        report[name] = dict(positions=sum(linear), squared=sum(squares), shards=linear)
    ordered = sorted(lengths)
    percentiles = {str(p): ordered[(p * size - 1) // 100] for p in (50, 90, 95, 100)}
    for metric, floor in [('positions', sum(lengths)), ('squared', sum(v * v for v in lengths))]:
        require(floor <= report['tokens'][metric] <= min(report[k][metric] for k in ('original', 'chars')),
                'Padding bound')
    return dict(lengths=percentiles, positions=sum(lengths), squared=sum(v * v for v in lengths), padded=report)


def probe(sample, processor, tokenizer):
    chars, lengths, stages = [], [], {}
    expected = tokenizer.token_to_id('<embedding>')
    errors = 0
    for i, text in enumerate(sample, 1):
        if text is not None:
            inputs = processor(text=text)
            ids = inputs['input_ids'][0].tolist()
            mask = inputs['attention_mask'][0].tolist()
            require(ids and ids[-1] == expected and mask == [1] * len(ids), 'Token mask')
            require(tuple(inputs['position_ids'].shape) == (3, 1, len(ids)), 'Position shape')
            reference = tokenizer.encode(render(text), add_special_tokens=False).ids
            errors += ids != reference
            chars.append(len(text))
            lengths.append(len(ids))
        if i in STAGES:
            budget()
            stages[str(i)] = dict(checked=len(chars), mismatches=errors,
                                  work=costs(chars, lengths) if len(chars) == i else None)
    require(len(sample) == STAGES[-1], 'Pilot incomplete')
    return stages


def run(processor, tokenizer):
    parent = ROOT / 'results/f3001'
    doc = receipt(parent, PARENT)
    roots = load_roots(parent / 'roots.bin', doc['roots'], Q + M)
    rows, ref = source()
    require(len(rows) == Q and doc['input_sha256']['collection.tsv'] == COLLECTION, 'Population')
    require(all(doc['input_sha256'][k] == v['sha256'] for k, v in ref['origins'].items()), 'Inputs')
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.stat().st_size == LENGTH, 'Corpus size')
    queries = query_rows(rows, doc)
    del rows
    symbols = set(processor.processor._special_tokens())
    require(symbols == MEDIA, 'Media markers')
    raw = (MODEL / 'tokenizer.json').read_bytes()
    require(sha(raw) == '4773b760be4a316c71d9718cc4cd5299a876b326b7ab665d1184a9aeebb8b05b', 'Tokenizer')
    markers = symbols | {t['content'] for t in json.loads(raw)['added_tokens']}
    require(all(t.startswith('<') for t in markers), 'Symbol prefix')
    documents = records(path, Q, M, COLLECTION, doc['order']['documents'])
    results, inputs = {}, {}
    for role, stream, offset, size in [('query', ((i, queries[i]) for i in range(Q)), 0, Q),
                                       ('document', documents, Q, M)]:
        start = time.process_time()
        results[role], inputs[role] = collect(stream, roots, offset, size, markers)
        results[role]['scan_cpu'] = time.process_time() - start
        budget()
    for role in inputs:
        start = time.process_time()
        results[role]['sample'] = probe(inputs[role], processor, tokenizer)
        results[role]['probe_cpu'] = time.process_time() - start
    return dict(sources=doc['input_sha256'], roots=doc['roots']['sha256'], order=doc['order'],
                markers=len(markers), roles=results)
