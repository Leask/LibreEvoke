"""TRAIN-only hypothesis-fixed evidence pairs. No evaluation split inputs."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import re
import subprocess
import unicodedata

from l3_supply import require


REV = 'cdb5c3d5eed6ead6e5a341c8e56e669bb666725b'
URL = (f'https://huggingface.co/datasets/stanfordnlp/snli/resolve/{REV}/'
       'plain_text/train-00000-of-00001.parquet')
SHA = 'ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620'
SIZE = 19614612
MODES = ('any', 'tf', 'length')


def raw():
    # Never pass downloaded text to a shell, logger or model code loader.
    p = subprocess.run([
        'curl', '-q', '--proto', '=https', '--proto-redir', '=https',
        '-fsSL', '--max-time', '90', '--max-filesize', str(SIZE), URL,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(p.returncode == 0 and len(p.stdout) == SIZE
            and sha256(p.stdout).hexdigest() == SHA, 'TRAIN identity')
    return p.stdout


def records(payload):
    import pyarrow.parquet as pq

    require(len(payload) == SIZE and sha256(payload).hexdigest() == SHA, 'TRAIN')
    table = pq.ParquetFile(BytesIO(payload))
    require(table.metadata.num_rows == 550152 and len(table.schema.names) == 3
            and set(table.schema.names) == {'premise', 'hypothesis', 'label'},
            'Contract')
    for batch in table.iter_batches(batch_size=8192, use_threads=False):
        cols = batch.to_pydict()
        yield from zip(cols['hypothesis'], cols['premise'], cols['label'], strict=True)


def words(s):
    return tuple(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))


def order(s):
    return sha256(b'L321a\0' + s.encode()).digest()


def signature(query, tokens, mode):
    require(mode in MODES, 'Mode')
    if mode == 'any':
        return ()
    count = Counter(tokens)
    tf = tuple(count[t] for t in sorted(set(query)))
    return tf if mode == 'tf' else (len(tokens), *tf)


def groups(rows):
    pairs = {}
    counts = Counter()
    for q, d, label in rows:
        require(type(q) is str and type(d) is str and type(label) is int
                and label in (-1, 0, 1, 2), 'Schema')
        counts[label] += 1
        # A later conflict can invalidate a previously valid edge.
        pairs[q, d] = pairs.get((q, d), 0) | (1 << (label + 1))

    eligible = defaultdict(dict)
    conflict = unknown = self_copy = empty = 0
    for (q, d), mask in pairs.items():
        conflict += int((mask >> 1).bit_count() > 1)
        unknown += mask & 1
        if mask not in (2, 4, 8):
            continue
        x, y = words(q), words(d)
        if not x or not y:
            empty += 1
        elif x == y:
            self_copy += 1
        else:
            eligible[q][d] = mask.bit_length() - 2
    summary = dict(labels={str(k): n for k, n in sorted(counts.items())},
                   rows=counts.total(), pairs=len(pairs), conflict=conflict,
                   unknown=unknown, empty=empty, self_copy=self_copy,
                   usable=sum(map(len, eligible.values())), questions=len(eligible))
    return {q: docs for q, docs in eligible.items()
            if 0 in docs.values() and max(docs.values()) > 0}, summary


def select(bank, negative, mode):
    require(negative in (1, 2) and mode in MODES, 'Contrast')
    taken = set()
    selected = []
    available = 0
    for q in sorted(bank, key=order):
        docs = bank[q]
        if negative not in docs.values():
            continue
        x = words(q)
        pos = sorted((p for p in docs if docs[p] == 0), key=order)
        neg = sorted((p for p in docs if docs[p] == negative), key=order)
        key = {d: words(d) for d in pos + neg}
        sig = {d: signature(x, t, mode) for d, t in key.items()}
        found = False
        for p in pos:
            for n in neg:
                if sig[p] != sig[n] or key[p] == key[n]:
                    continue
                if not found:
                    found = True
                    available += 1
                if x in taken or key[p] in taken or key[n] in taken:
                    continue
                taken.update((x, key[p], key[n]))
                selected.append((q, p, n))
                break
            else:
                continue
            break
    require(len(taken) == 3 * len(selected), 'Reused text')
    return available, selected


def digest(rows):
    data = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()
    return sha256(data).hexdigest()


def check(rows, chosen):
    # Invert the lookup: track only requested edges across the complete input.
    expected = {}
    for (g, mode), triples in chosen.items():
        used = set()
        for q, a, b in triples:
            x, y, z = map(words, (q, a, b))
            for t in (x, y, z):
                require(t and t not in used, 'Overlap')
                used.add(t)
            if mode != 'any':
                require(all(y.count(t) == z.count(t) for t in x), 'TF')
            if mode == 'length':
                require(len(y) == len(z), 'Length')
            for d, label in ((a, 0), (b, g)):
                require(expected.setdefault((q, d), label) == label, 'Edge')
    observed = set()
    for q, d, g in rows:
        if (q, d) in expected:
            require(expected[q, d] == g, 'Conflicting source')
            observed.add((q, d))
    require(observed == expected.keys(), 'Missing pair')


def census(payload):
    bank, summary = groups(records(payload))
    results, chosen = {}, {}
    for g in (2, 1):
        for mode in MODES:
            n, triples = select(bank, g, mode)
            chosen[g, mode] = triples
            results[f'{g}_{mode}'] = dict(available=n, disjoint=len(triples),
                                          digest=digest(triples))
    check(records(payload), chosen)
    overlap = {}
    for mode in MODES:
        a, b = (chosen[g, mode] for g in (2, 1))
        shared = {words(t) for r in a for t in r} & {words(t) for r in b for t in r}
        overlap[mode] = dict(texts=len(shared), queries=len(
            {words(q) for q, _, _ in a} & {words(q) for q, _, _ in b}))
    selected = next((m for m in reversed(MODES) if len(chosen[2, m]) >= 256), None)
    return dict(source=SHA, revision=REV, census=summary, enrolled=results,
                overlap=overlap, primary=selected)


if __name__ == '__main__':
    print(json.dumps(census(raw()), sort_keys=True, allow_nan=False))
