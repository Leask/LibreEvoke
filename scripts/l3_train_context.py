"""FIT-only material for L3.10. The custodian, not this module, owns all I/O."""

from io import BytesIO
import json
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from l3_dense_binding import FIT, frame, student, texts
from l3_query_grading import DOCUMENTS, QUESTIONS, parents
from l3_supply import require
from l3_supply_run import sha
from l3_train_audit import PINS
from l3_train_policy import SEEDS
from l3_train_repair import diagnose, problem, summarize
from l3_train_terminal import IDENTITY, LEXICAL


class Context(NamedTuple):
    positions: np.ndarray
    roots: np.ndarray
    terms: tuple
    signs: np.ndarray
    qk: np.ndarray
    qw: np.ndarray
    dk: np.ndarray
    dw: np.ndarray
    lex: np.ndarray


def visible_signs(draw, data):
    """The only sign input: both.json's exact compact prefix."""
    require(sha(data) == draw['files']['both.json'] and data.startswith(b'[['),
            'Sign identity')
    cursor = 0
    for i in range(1, FIT + 1):
        end = data.index(b'],[', cursor)
        if i in (32, FIT):
            piece = data[:end + 1] + b']'
            require(sha(piece) == draw['prefixes'][str(i)]['labels']['both'],
                    'Sign prefix')
        cursor = end + 3
    rows = json.loads(piece)
    require(len(rows) == FIT and all(type(row) is list and len(row) == 2
                                    and all(type(v) is int and abs(v) == 1 for v in row)
                                    for row in rows), 'Expected two signs')
    return np.asarray(rows, dtype=np.int8)


def positions(fit, questions, documents, tokenizer):
    require(questions.keys() == set(fit.topics)
            and documents.keys() == {v for row in fit.positions for v in row},
            'Display scope')
    queries = student(tokenizer, questions, 'query')
    docs = student(tokenizer, documents, 'document')
    ordered = []
    for topic, group, display in zip(fit.topics, fit.positions, fit.displays, strict=True):
        view, _ = display
        lookup = {docs[p]: p for p in group}
        require(queries[topic] == view.query and len(lookup) == 5
                and set(view.documents) == lookup.keys(), 'Student binding')
        ordered.append([lookup[raw] for raw in view.documents])
    return np.asarray(ordered, dtype=np.int32)


def ownership(graph, fit, raw):
    meta = graph['roots']
    total = QUESTIONS + DOCUMENTS
    require(meta['entries'] == total and len(raw) == meta['size'] == 4 * total
            and sha(raw) == meta['sha256'], 'Graph identity')
    mapping = np.frombuffer(raw, dtype='<u4')
    require(np.all(mapping <= np.arange(total)) and np.array_equal(mapping[mapping], mapping),
            'Root closure')
    groups = mapping[list(fit.topics)]
    docs = mapping[QUESTIONS:][np.asarray(fit.positions)]
    require(len(set(groups)) == FIT and np.all(np.bincount(mapping[:QUESTIONS])[groups] == 1)
            and np.all(groups[:, None] == docs), 'Group overlap or wrong owner')
    return groups


def features(fit, record, load):
    require(record['draw'] == PINS['ta3103'] and record['model'] == IDENTITY['model']
            and record['source'] == IDENTITY['source'], 'Feature lineage')
    columns = ('qk', 'qw', 'dk', 'dw', 'lex')
    arrays = []
    for start, stop in ((0, 32), (32, FIT)):
        name = f'block-{start}-{stop}.npz'
        raw = load('tb3101', name)
        require(sha(raw) == record['files'][name], 'Feature checksum')
        with np.load(BytesIO(raw), allow_pickle=False) as fd:
            require(len(fd.files) == len(set(fd.files))
                    and set(fd.files) == {*columns, 'vectors', 'ties'}, 'Feature columns')
            block = {k: fd[k] for k in columns}
        n = stop - start
        for role, shape in [('q', (n, 64)), ('d', (n, 5, 192))]:
            k, w = block[role + 'k'], block[role + 'w']
            require(k.shape == w.shape == shape and k.dtype.str == '<i4'
                    and w.dtype.str == '<f4' and k.min() >= 0 and k.max() < 32768
                    and np.all(np.diff(k, axis=-1) > 0) and w.min() >= 0
                    and w.max(axis=-1).min() > 0 and np.isfinite(w).all()
                    and np.array_equal(w, w.astype('f2')), 'Posting layout')
        require(block['lex'].dtype.str == '<f8' and np.array_equal(
            block['lex'], [offset for _, offset in fit.displays[start:stop]]
        ), 'Saved offsets')
        arrays.append(block)
    return tuple(np.concatenate([b[k] for b in arrays]) for k in columns)


def project(load, documents, tokenizer, probe):
    """Pinned byte provider and verified selected-document reader, no teacher.

    Caller authenticates all terminals, lexical cache, tokenizer and probe.
    The document reader must verify the entire source hash and ordinal order.
    """
    draw, graph = parents(load('ta3103', 'receipt.json'), load('f3001', 'receipt.json'))
    raw = load('tb3101', 'receipt.json')
    require(sha(raw) == PINS['tb3101'] and draw['parents']['tf'] == LEXICAL
            and draw['sources']['collection.tsv'] == IDENTITY['corpus']
            and draw['order']['documents'] == IDENTITY['order'], 'Provenance')
    fit = frame(draw, load('ta3103', 'roles.json'), load('ta3103', 'inputs.json'),
                QUESTIONS, DOCUMENTS)
    groups = ownership(graph, fit, load('f3001', 'roots.bin'))
    selected = {v for group in fit.positions for v in group}
    questions = texts(draw, fit.topics, load('source', 'qrels.train.tsv'),
                      load('source', 'queries.train.tsv'))
    pos = positions(fit, questions, documents(selected), tokenizer)
    tokens = tuple(tuple(sorted(probe(questions[t]))) for t in fit.topics)
    block = features(fit, json.loads(raw)['result'], load)
    signs = visible_signs(draw, load('ta3103', 'both.json'))
    return Context(pos, groups, tokens, signs, *block)


def training(partition, fold, source):
    """Use only 192 non-held singleton groups, in original ordinal order."""
    require(partition in SEEDS and type(fold) is int and 0 <= fold < 4
            and source.positions.shape == (FIT, 5)
            and np.unique(source.positions).size == 5 * FIT
            and source.roots.shape == (FIT,) and len(set(source.roots)) == FIT,
            'Partition identity')
    held = np.random.default_rng(partition).permutation(FIT).reshape(4, -1)[fold]
    keep = np.setdiff1d(np.arange(FIT), held)
    return Context(*(tuple(a[i] for i in keep) if name == 'terms' else a[keep]
                     for name, a in source._asdict().items()))


def direct(query, values, keys, weights):
    lookup = dict(zip(query.tolist(), values.tolist(), strict=True))
    return [sum(lookup.get(k, 0.) * v for k, v in zip(ks, ws, strict=True))
            for ks, ws in zip(keys.tolist(), weights.tolist(), strict=True)]


def banks(x, lexical, expected_alpha):
    """One small fold, no held vectors, fixed caller order, no relevance mining."""
    n = len(x.roots)
    require(n == 192 and len(set(x.roots)) == n and x.positions.shape == (n, 5)
            and len(np.unique(x.positions)) == 5 * n, 'Fold size or overlap')
    reference = np.array([direct(*row) for row in zip(x.qk, x.qw, x.dk, x.dw, strict=True)])

    def rms(a):
        return float(np.sqrt(np.mean((a - a.mean(axis=1, keepdims=True)) ** 2)))

    temp, scale = rms(reference), rms(x.lex)
    require(min(temp, scale) > 0. and np.isfinite(temp + scale), 'Calibration collapse')
    alpha = temp / scale
    require(np.isclose(alpha, expected_alpha, rtol=1.e-12, atol=0.),
            'L3.2 fold calibration mismatch')
    dk = x.dk.reshape(5 * n, -1)
    dw = x.dw.reshape(dk.shape).astype(float)
    ptr = np.arange(0, dw.size + 1, dk.shape[1], dtype=np.int32)
    sparse = csr_matrix((dw.ravel(), dk.ravel(), ptr), shape=(5 * n, 32768))
    for i in range(n):
        # Mark active query coordinates once; do not scatter a dense document bank.
        ordinals = np.full(32768, -1, dtype=np.int32)
        ordinals[x.qk[i]] = np.arange(len(x.qk[i]))
        mapped = ordinals[dk]
        row, col = np.nonzero(mapped >= 0)
        hits = np.zeros((5 * n, len(x.qk[i])))
        hits[row, mapped[row, col]] = dw[row, col]
        w = x.qw[i].astype(float)
        dense = np.zeros(32768)
        dense[x.qk[i]] = w
        score = hits @ w
        own = slice(5 * i, 5 * i + 5)
        require(np.array_equal(score, sparse @ dense)
                and np.array_equal(score[own], reference[i]), 'Semantic mismatch')
        lex = lexical.score(x.terms[i], 1., positions=x.positions.ravel()).scores
        require(lex.shape == (5 * n,) and np.array_equal(lex[own], x.lex[i]),
                'Lexical mismatch')
        first = 5 * i
        order = np.r_[first:first + 5, 0:first, first + 5:5 * n]
        yield problem(w, hits[order], lex[order], x.signs[i], alpha, temp)


def study(source, lexical, scales, check):
    """Aggregate-only, after explicit admission. Caller enforces CPU/time limits."""
    result = {}
    for seed in SEEDS:
        for fold in range(4):
            check()
            rows = []
            train = training(seed, fold, source)
            for bank in banks(train, lexical, scales[str(seed)][fold]):
                check()
                rows.append(diagnose(bank))
            require(len(rows) == 192, 'Incomplete fold')
            result[f'{seed}-{fold}'] = summarize(rows)
    return result
