"""Offline title provenance assay on the first 250 L1 reports only."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np
import regex
from scipy.sparse import csr_matrix

from l3_competing import Problem, active, all_ratios
from l3_lex_cache import key
from l3_lex_score import Lexical
from l3_supply import require
from l3_train_heads import ALPHA
from l3_visibility import payload, raw_inputs


CORPUS = '0d2a04e7c1cd4e3db3c1abc3c8ea57e75c6e2d775326a27195a2f58aa6f6c366'
N = 250
K = 10


def clean(s):
    s = re.sub(r'```.*?```|`[^`]*`', '', s, flags=re.S)
    s = re.sub(r'!?\[[^\]]*\]\([^)]*\)|https?://[^\s)]+', '', s)
    return ''.join(regex.findall(r'\p{Script=Han}', s))


def material():
    folder = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
    titles, bodies = [], []
    h = sha256()
    for i in range(1, N + 1):
        file, = [p for p in folder.glob(f'l1-{i}-*.zh.md')
                 if not p.name.endswith('-decisions.zh.md')]
        require(file.is_file() and not file.is_symlink(), 'Source')
        raw = file.read_bytes()
        h.update(file.name.encode() + b'\0' + raw + b'\0')
        heading, body = raw.decode().split('\n', 1)
        require(heading.startswith('# '), 'Heading')
        titles.append(clean(heading))
        bodies.append(clean(body)[:200])
    require(h.hexdigest() == CORPUS and all(titles) and all(bodies), 'Report input')
    return titles, bodies


def bigrams(text):
    return [text[i:i + 2] for i in range(len(text) - 1)]


def lexical(docs):
    tokens = [bigrams(doc) for doc in docs]
    vocab = sorted({t for row in tokens for t in row})
    ids = {t: i for i, t in enumerate(vocab)}
    ptr, columns, freq = [0], [], []
    for row in tokens:
        for token, count in Counter(row).items():
            columns.append(ids[token])
            freq.append(count)
        ptr.append(len(freq))
    rows = csr_matrix((np.asarray(freq, np.int32), columns, ptr), shape=(len(docs), len(vocab)))
    lengths = np.asarray(list(map(len, tokens)), np.int32)
    keys = np.asarray([key(t) for t in vocab], dtype='V32')
    return Lexical(rows.tocsc(), lengths, keys)


def codes(model, tok, basis, texts, role):
    from l3_train_features import batch

    tokens = [payload(ids, role) for ids in raw_inputs(tok, texts)]
    chunks = [batch(model, role, tokens[j:j + 8], basis) for j in range(0, len(tokens), 8)]
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


def describe(rows):
    stats = Counter(r['state'] for r in rows)
    misses = [r for r in rows if r['state'] == 'miss']
    for name in ('spectral', 'box'):
        ruled = [r[name] == K for r in misses]
        found = [r['matrix_witness'] or (name == 'box' and r['extra_box_witness']) for r in misses]
        require(not any(a and b for a, b in zip(ruled, found, strict=True)), 'Contradiction')
        hits = [r for r in found if r]
        stats[name] = dict(
            excluded=sum(ruled), witnessed=len(hits),
            unknown=len(misses) - sum(ruled) - len(hits),
            fresh_ahead=sum(r.new_rivals for r in hits),
            with_fresh_ahead=sum(r.new_rivals > 0 for r in hits),
        )
    stats['strict_box_only'] = sum(r['spectral'] == K and r['extra_box_witness'] is not None
                                   for r in misses)
    return dict(stats)


def off_diagonal(scores, target, k):
    """Count strict top-k positions apart from the correct original."""
    edge = np.partition(scores, -k - 1)[-k - 1]
    pad = max(1., float(scores.max())) * 1e-9
    strict = (scores > 0) & (edge - scores < -pad)
    require(strict[target] == (active(scores, target, k) == 'hit'), 'Boundary')
    strict[target] = False
    return int(strict.sum())


def status(row, mode):
    if row['state'] != 'miss':
        return row['state']
    if row[mode] == K:
        return 'excluded'
    if row['matrix_witness'] or (mode == 'box' and row['extra_box_witness']):
        return 'witness'
    return 'unknown'


def paired(rows):
    result = {}
    for mode in ('spectral', 'box'):
        table = Counter()
        for row in rows:
            triple = [status(row[k], mode) for k in ('hybrid', 'sae')] + [row['lexical']]
            table['/'.join(triple)] += 1
        result[mode] = dict(sorted(table.items()))
    return result


def vetoes(problem, row):
    if row['hybrid']['state'] != 'miss' or row['hybrid']['spectral'] != K:
        return {}
    proof = all_ratios(problem)
    for mode, (_, blocked) in proof.items():
        if blocked:
            # A zero-score target may still have ten strictly better rivals.
            b = problem.b
            pad = 1e-9 * max(1., float(b.max()))
            require(status(row['hybrid'], mode) == status(row['sae'], mode) == 'excluded'
                    and active(b, problem.t, K) == row['lexical']
                    and np.count_nonzero(b - b[problem.t] > pad) >= K,
                    'Endpoint contradiction')
    return proof


def compare(titles, bodies, queries, docs, n):
    bank = lexical(bodies)
    x = np.zeros((len(bodies), 32768), np.float64)
    np.put_along_axis(x, docs['keys'], docs['weights'], axis=1)
    require(np.array_equal(np.take_along_axis(x, docs['keys'], axis=1), docs['weights']),
            'Document scatter')
    out = {}
    for offset in (0, 1):
        rows = []
        wrong = Counter()
        proofs = []
        for i in range(n):
            q = (i + offset) % len(titles)
            keys, w = queries['keys'][q], queries['weights'][q].astype(np.float64)
            inputs = (keys, w, *queries['vectors'][q])
            impacts = x[:, keys]
            terms = bigrams(titles[q])
            b = bank.score(terms, ALPHA).scores
            sae = Problem(inputs, impacts, np.zeros_like(b), i, K)
            hybrid = Problem(inputs, impacts, b, i, K)
            full = np.zeros(32768)
            full[keys] = w
            direct = bank.score(terms, ALPHA, initial=x @ full).scores
            require(np.allclose(hybrid.base, direct, rtol=1e-12, atol=1e-13),
                    'Full score mismatch')
            if offset == 0:
                for tag, scores in (('hybrid', hybrid.base), ('sae', sae.base), ('lexical', b)):
                    wrong[tag] += off_diagonal(scores, q, K)
            rows.append(dict(hybrid=hybrid.assess(), sae=sae.assess(),
                             lexical=active(b, i, K)))
            proofs.append(vetoes(hybrid, rows[-1]))
        counts = {method: describe([r[method] for r in rows]) for method in ('hybrid', 'sae')}
        counts['lexical'] = dict(Counter(r['lexical'] for r in rows))
        counts.update(first16=fingerprint(rows[:16]), all=fingerprint(rows))
        counts['paired'] = paired(rows)
        counts['all_ratios'] = {
            mode: [sum(p[mode][j] for p in proofs if p) for j in (0, 1)]
            for mode in ('box', 'spectral')
        }
        counts['proofs'] = fingerprint(proofs)
        if not offset:
            counts['uniform_wrong'] = {k: v / (len(bodies) - 1) for k, v in wrong.items()}
        out['cyclic' if offset else 'linked'] = counts
    return out


def main(folder, source, n):
    tick = time.monotonic()
    import torch
    from l3_coupled_probe import MULTI, SOURCE
    from l3_query_origin import load

    require(n in (16, N), 'Size')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(31011)
    titles, bodies = material()
    model, tok = load(folder, source)
    with torch.inference_mode():
        basis = torch.nn.functional.normalize(model.head.W_enc.T @ model.head.lift.weight, dim=1)
        docs = codes(model, tok, basis, bodies, 'document')
        query = codes(model, tok, basis, titles[:24 if n == 16 else N], 'query')
    result = compare(titles, bodies, query, docs, n)
    versions = {pkg: version(pkg) for pkg in
                ('torch', 'transformers', 'tokenizers', 'numpy', 'scipy', 'regex')}
    require(versions['torch'] == '2.9.1' and versions['transformers'] == '5.11.0'
            and versions['tokenizers'] == '0.22.2', 'Runtime')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        rss *= 1024
    elapsed = time.monotonic() - tick
    require(rss < 4 * 2 ** 30 and elapsed < 300, 'Stop')
    return dict(revision=MULTI, source=SOURCE, versions=versions, n=n, total=N, k=K,
                corpus=CORPUS, cleaned=fingerprint([titles, bodies]), alpha=ALPHA,
                repeated_titles=N - len(set(titles)), repeated_prefixes=N - len(set(bodies)),
                heading_in_body=sum(a in b for a, b in zip(titles, bodies, strict=True)),
                heading_lengths=[min(map(len, titles)), max(map(len, titles))],
                body_lengths=[min(map(len, bodies)), max(map(len, bodies))],
                results=result, peak_bytes=rss, elapsed_s=elapsed)


if __name__ == '__main__':
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])),
                     sort_keys=True, allow_nan=False))
