"""Independent CPU witnesses of L3.3 document inputs, code reuse and dispersion."""

from collections import Counter
from hashlib import sha256
from itertools import islice

import numpy as np

from l3_stream import ATOMS
from l3_supply import require
from l3_visibility import CONTENT, ROLES, raw_inputs, witness


def prior_codes(tokens, keys, weights):
    """Only a previously authenticated document projection may enter here."""
    n = len(tokens)
    require(n > 0 and keys.shape == weights.shape == (n, 192)
            and keys.dtype == np.dtype('<i4') and weights.dtype == np.dtype('<f4')
            and keys.min() >= 0 and keys.max() < ATOMS
            and np.all(keys[:, 1:] > keys[:, :-1])
            and np.isfinite(weights).all() and weights.min() >= 0.
            and weights.max(axis=1).min() > 0. and weights.max() <= 65504.
            and np.array_equal(weights, weights.astype('<f2')), 'Prior D192')
    cache = {}
    for token, ids, mass in zip(tokens, keys, weights, strict=True):
        require(type(token) is bytes and 16 <= len(token) <= 2048
                and len(token) % 4 == 0 and token not in cache, 'Prior token')
        seq = np.frombuffer(token, dtype='<u4')
        require(tuple(seq[:2]) == (2, ROLES['document']) and seq[-1] == 1, 'Document role')
        take = mass > 0
        cache[token] = ids[take].astype('<u2').tobytes(), mass[take].astype('<f2').tobytes()
    return cache


def marked(tok, records, cache, counts):
    """Only the authenticated document side, never dual-view or question inputs."""
    rows = iter(records)
    total = 0
    while group := list(islice(rows, 16)):
        texts = [text for _, text in group]
        raw = raw_inputs(tok, texts)
        require(len(raw) == len(group) and all(raw), 'Token coverage')
        tokens = []
        for (i, _), ids in zip(group, raw, strict=True):
            require(i == total, 'Input ordinal')
            total += 1
            counts['raw_tokens'] += len(ids)
            counts['truncated'] += int(len(ids) > CONTENT)
            counts['lost_tokens'] += max(0, len(ids) - CONTENT)
            seq = [2, ROLES['document'], *ids[:CONTENT], 1]
            tokens.append(np.asarray(seq, dtype='<u4').tobytes())
        if total <= 32 or any(token in cache for token in tokens):
            witness(tok, texts, 'document', raw)
        yield from tokens


def centered(df, mass, squared, n):
    """Disjoint document statistics, not utility, traffic or a pruning rule."""
    require(n > 0 and df.shape == mass.shape == squared.shape
            and df.dtype == np.int64 and df.min() >= 0 and df.max() <= n
            and np.isfinite(mass).all() and np.isfinite(squared).all()
            and (mass >= 0).all() and (squared >= 0).all()
            and np.array_equal(df > 0, mass > 0)
            and np.array_equal(df > 0, squared > 0), 'Population')
    live = mass / np.maximum(df, 1)
    presence = (1. - df / n) * live * mass / n
    residual = (squared - mass * live) / n
    require(np.all(residual >= -1.e-12 * squared / n), 'Inconsistent moments')
    residual = np.maximum(residual, 0.)
    result = {}
    bands = {
        'unused': df == 0,
        'rare': (df > 0) & (100 * df < n),
        'moderate': (100 * df >= n) & (10 * df < n),
        'common': (10 * df >= n) & (2 * df < n),
        'majority': 2 * df >= n,
    }
    for name, take in bands.items():
        a, b = float(presence[take].sum()), float(residual[take].sum())
        result[name] = dict(atoms=int(take.sum()), postings=int(df[take].sum()),
                            squared_mass=float(squared[take].sum()), presence=a,
                            amplitude=b, variance=a + b)
    return result


class Replay:
    """Use exact bytes for cache and intra-shard ties. Never merge corpus rows."""

    def __init__(self, cache):
        self.cache = cache
        self.restored = set()
        self.first = {}
        self.stats = Counter()
        self.mass = np.zeros(ATOMS, dtype=np.float64)
        self.squared = np.zeros_like(self.mass)
        self.df = np.zeros(ATOMS, dtype=np.int64)

    def accept(self, side, tokens, ptr, keys, half):
        count = side['count']
        sizes = np.diff(ptr.astype(np.int64))
        require(len(tokens) == count and ptr.shape == (count + 1,) and ptr[0] == 0
                and ptr[-1] == len(keys) == side['postings'] and keys.shape == half.shape
                and sizes.min() > 0 and sizes.max() <= 192 and keys.max() < ATOMS
                and np.isfinite(half).all() and half.min() > 0., 'Row population')
        # Independent monotonicity check in the joint (row, atom) domain.
        coords = np.repeat(np.arange(count, dtype=np.int32), sizes) * ATOMS + keys
        require((coords[1:] > coords[:-1]).all(), 'Coordinate order')
        fresh = {}
        hits = 0
        frame = sha256()
        for i, token in enumerate(tokens):
            require(token, 'Missing document tokens')
            frame.update(len(token).to_bytes(4, 'little'))
            frame.update(token)
            span = slice(ptr[i], ptr[i + 1])
            pair = keys[span].tobytes(), half[span].tobytes()
            if token in self.cache:
                require(pair == self.cache[token], 'Prior code mismatch')
                self.restored.add(token)
                hits += 1
            else:
                require(fresh.setdefault(token, pair) == pair, 'Intra-shard alias drift')

            fingerprint = sha256(token).digest()
            support, value = (sha256(v).digest() for v in pair)
            if fingerprint in self.first:
                k, v = self.first[fingerprint]
                self.stats['duplicates'] += 1
                self.stats['support_drift'] += int(k != support)
                self.stats['amplitude_drift'] += int(k == support and v != value)
            else:
                self.first[fingerprint] = support, value

        require(side['tokens'] == frame.hexdigest() and side['fresh'] == len(fresh)
                and side['reused'] == hits, 'Replay identity')
        self.stats.update(rows=count, fresh=len(fresh), reused=hits,
                          local=count - hits - len(fresh), saturated=int((sizes == 192).sum()))
        x = half.astype(np.float64)
        self.df += np.bincount(keys, minlength=ATOMS)
        self.mass += np.bincount(keys, weights=x, minlength=ATOMS)
        self.squared += np.bincount(keys, weights=x * x, minlength=ATOMS)

    def finish(self, census, result):
        s = self.stats
        require(self.restored == self.cache.keys() and len(self.restored) == result['restored']
                and s['rows'] == result['docs'] == census['records']
                and s['duplicates'] == census['duplicates'] == s['rows'] - len(self.first)
                and s['fresh'] == result['encoded'] and s['reused'] == result['reused']
                and int(self.df.sum()) == result['postings'], 'Replay totals')
        require(all(s[name] == census[name] for name in
                    ('raw_tokens', 'truncated', 'lost_tokens')), 'Tokenizer census')
        return dict(positions=s['rows'], restored=len(self.restored), reused=s['reused'],
                    fresh=s['fresh'], local_aliases=s['local'], saturated=s['saturated'],
                    duplicates=s['duplicates'], support_drift=s['support_drift'],
                    amplitude_drift=s['amplitude_drift'],
                    needs_review=bool(s['support_drift'] or s['amplitude_drift']),
                    distribution=centered(self.df, self.mass, self.squared, s['rows']))
