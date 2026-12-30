"""Directional service retrieval: route existing atoms, never add a posting."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import re

import numpy as np
from scipy.sparse import csr_matrix

from l3_lex_cache import key
from l3_lex_score import Lexical
from l3_supply import require
from l3_train_heads import ALPHA


SEED = 31011
WIDTH = 32768
ARMS = ('original', 'annotated', 'position', 'learned', 'swapped', 'inverted')
INVERT = np.array([0, 2, 1])
CATALOGS = {
    'language': (
        'English French Spanish German Chinese Arabic Korean Hindi '
        'Japanese Dutch Greek Polish',
        ('I need translation from {a} into {b}.',
         'I need translation into {b} from {a}.'),
        ('This service translates {a} text into {b} only.',
         'This service provides output in {b} for input in {a} only.'),
    ),
    'parcel': (
        'London Paris Boston Madrid Seoul Tokyo Rome Berlin Cairo Oslo Lima Dublin',
        ('Ship a parcel from {a} to {b}.',
         'Ship a parcel to {b} from {a}.'),
        ('Courier pickup in {a} and delivery in {b}.',
         'Courier delivery in {b} and pickup in {a}.'),
    ),
    'file': (
        'PNG JPEG GIF BMP TIFF WEBP SVG PDF ICO AVIF HEIC RAW',
        ('Convert a file from {a} to {b}.',
         'Convert a file to {b} from {a}.'),
        ('One way converter reads {a} and writes {b}.',
         'One way converter writes {b} and reads {a}.'),
    ),
}


@dataclass(frozen=True)
class Example:
    domain: str
    layout: int
    text: str
    spans: tuple


def samples(role, n):
    require(role in ('query', 'document') and n in (4, 12), 'Scope')
    # Keep the entire pilot at the front, including identical batch boundaries.
    rows = []
    for j in range(1, n):
        for i in range(j):
            for domain, (names, queries, docs) in CATALOGS.items():
                words = names.split()
                for layout, pattern in enumerate(queries if role == 'query' else docs):
                    for a, b in ((words[i], words[j]), (words[j], words[i])):
                        text = pattern.format(a=a, b=b)
                        require(text.count(a) == text.count(b) == 1, 'Ambiguous span')
                        spans = tuple((text.index(x), text.index(x) + len(x)) for x in (a, b))
                        require(int(spans[0] > spans[1]) == layout, 'Layout')
                        rows.append(Example(domain, layout, text, spans))
    require(len(set(x.text for x in rows)) == len(rows), 'Duplicate')
    return rows


def labels(example, offsets):
    # BOS, role prefix, content, EOS. Do not label pure whitespace.
    y = np.zeros(len(offsets) + 3, dtype=np.int64)
    for tag, (a, b) in enumerate(example.spans, 1):
        covered = set()
        for index, (start, end) in enumerate(offsets, 2):
            require(0 <= start <= end <= len(example.text), 'Offset')
            if max(a, start) < min(end, b):
                require(not y[index] and not example.text[start:a].strip()
                        and not example.text[b:end].strip(), 'Crossing')
                y[index] = tag
                covered.update(range(max(a, start), min(b, end)))
        require(len(covered) == b - a, 'Incomplete span')
    return y


@dataclass(frozen=True)
class Code:
    example: Example
    hidden: np.ndarray
    tags: np.ndarray
    winners: np.ndarray
    keys: np.ndarray
    weights: np.ndarray


def shifted(tags, flip):
    return INVERT[tags] if flip else tags


def fit(rows, held, corrupt=False):
    """Equal total class mass. Each sentence gets one independent swap."""
    train = [row for row in rows if row.example.domain != held]
    require({r.example.domain for r in train} == set(CATALOGS) - {held}, 'Training domains')
    rng = np.random.default_rng(SEED)
    y = np.concatenate([shifted(r.tags, corrupt and rng.integers(2)) for r in train])
    x = np.vstack([r.hidden for r in train]).astype(np.float64)
    x = np.column_stack((x, np.ones(len(x))))
    counts = np.bincount(y, minlength=3)
    require(x.shape == (len(y), 129) and counts.shape == (3,) and min(counts) > 0,
            'Probe inputs')
    rhs = x.T / (3 * counts[y])
    gram = rhs @ x + .001 * np.eye(x.shape[1])
    head = np.linalg.solve(gram, rhs @ np.eye(3)[y])
    require(np.isfinite(head).all(), 'Head')
    return head


def predict(row, head):
    return (row.hidden @ head[:-1] + head[-1]).argmax(axis=1)


def confusion(rows, head):
    actual = np.concatenate([r.tags for r in rows])
    guess = np.concatenate([predict(r, head) for r in rows])
    return np.bincount(3 * actual + guess, minlength=9).reshape(3, 3).tolist()


def routing(row, mode, heads, document):
    if mode == 'original':
        return row.keys
    if mode in ('annotated', 'position'):
        tags = shifted(row.tags, mode == 'position' and row.example.layout == 1)
    else:
        require(mode in ('learned', 'inverted', 'swapped'), 'Unknown routing')
        tags = predict(row, heads[int(mode == 'swapped')])
        tags = shifted(tags, mode == 'inverted' and document)
    return 3 * row.keys + tags[row.winners]


def matrix(rows, mode, heads, document):
    keys = [routing(r, mode, heads, document) for r in rows]
    ptr = np.cumsum([0] + list(map(len, keys)))
    data = np.concatenate([r.weights for r in rows]).astype(np.float64)
    width = WIDTH if mode == 'original' else WIDTH * 3
    cols = np.concatenate(keys)
    require(data.shape == cols.shape and len(data) == ptr[-1] and np.all(data > 0)
            and np.isfinite(data).all() and cols.min() >= 0 and cols.max() < width,
            'Posting')
    x = csr_matrix((data, cols, ptr), shape=(len(rows), width))
    require(x.has_canonical_format, 'Duplicate or unordered atom')
    return x


def words(row):
    return re.findall('[a-z]+', row.example.text.casefold())


def lexical(queries, docs):
    tokens = [words(d) for d in docs]
    vocab = sorted(set(t for row in tokens for t in row))
    ptr, cols, freq = [0], [], []
    for row in tokens:
        for term, tf in sorted(Counter(row).items()):
            cols.append(vocab.index(term))
            freq.append(tf)
        ptr.append(len(cols))
    tf = csr_matrix((np.asarray(freq, np.int32), cols, ptr), shape=(len(docs), len(vocab)))
    bank = Lexical(tf.tocsc(), np.array(list(map(len, tokens)), np.int32),
                   np.array([key(t) for t in vocab], dtype='V32'))
    results = [bank.score(words(q), ALPHA) for q in queries]
    x = np.vstack([r.scores for r in results])
    require(np.array_equal(x[:, ::2], x[:, 1::2])
            and np.array_equal(x[::2], x[1::2]), 'Bag asymmetry')
    return x, np.array([r.full_visits for r in results]), bank


def measure(scores, visits):
    n = len(scores)
    require(n >= 2 and n % 2 == 0 and scores.shape == (n, n)
            and np.isfinite(scores).all() and scores.min() >= 0
            and visits.shape == (n,) and min(visits) >= 0, 'Scores')
    ids = np.arange(n)
    pos = scores.diagonal()
    margins = pos - scores[ids, ids ^ 1]
    a, b = margins[::2], margins[1::2]
    both = (a > 0) & (b > 0)
    # Verify the interaction test away from roundoff at the absolute boundary.
    robust = (np.abs(a) > 1e-12) & (np.abs(b) > 1e-12)
    require(np.array_equal(both[robust], (a + b > np.abs(a - b))[robust]), 'Interaction')
    top = (pos > 0) & ((scores >= pos[:, None]).sum(1) == 1)
    require(not np.any(top & (margins <= 0)), 'Full containment')
    return dict(both=int(both.sum()), interaction=int((a + b > 0).sum()),
                tied=int((margins == 0).sum()), top1=int(top.sum()),
                mean_visits=float(visits.mean()),
                p95_visits=int(np.sort(visits)[(95 * n - 1) // 100]),
                scores=sha256(scores.astype('<f8').tobytes()).hexdigest())


def check_pairs(q, d, scores):
    """Independent postings lookup, not a second pass in a live retriever."""
    for i in range(q.shape[0]):
        left = dict(zip(q.indices[q.indptr[i]:q.indptr[i + 1]],
                        q.data[q.indptr[i]:q.indptr[i + 1]], strict=True))
        for j in (i, i ^ 1):
            start, end = d.indptr[j:j + 2]
            score = sum(left.get(k, 0.) * v for k, v in
                        zip(d.indices[start:end], d.data[start:end], strict=True))
            require(score == scores[i, j], 'Sparse disagreement')


def score(queries, docs, heads):
    lex, fixed, bank = lexical(queries, docs)
    result = {'bm25': measure(lex, fixed)}
    base = None
    for mode in ARMS:
        q = matrix(queries, mode, heads, False)
        d = matrix(docs, mode, heads, True)
        sem = (q @ d.T).toarray()
        check_pairs(q, d, sem)
        df = np.bincount(d.indices, minlength=d.shape[1])
        visits = np.add.reduceat(df[q.indices], q.indptr[:-1])
        if mode == 'original':
            base = visits
        require(np.all(visits <= base), 'Visits')
        combined = np.vstack([bank.score(words(row), ALPHA, initial=sem[i]).scores
                              for i, row in enumerate(queries)])
        require(np.allclose(combined, sem + lex, atol=1e-13, rtol=1e-12), 'Lexical addition')
        result[mode] = dict(**measure(combined, visits + fixed),
                            document_keys=int(np.count_nonzero(df)),
                            q_nnz=q.nnz, d_nnz=d.nnz, semantic_visits=int(visits.sum()))
    return result


def gate(result, size):
    n = size * (size - 1)
    require(set(result) == set(CATALOGS), 'Domains')
    votes = {}
    for name, record in result.items():
        layouts = record['scores']
        require(set(layouts) == {'00', '01', '10', '11'}, 'Layouts')
        opposite = {a: sum(layouts[x][a]['both'] for x in ('01', '10')) for a in ARMS}
        full = {a: sum(tab[a]['top1'] for tab in layouts.values()) for a in ARMS}
        advance = opposite['learned'] - max(opposite[a] for a in
                                            ('original', 'position', 'swapped'))
        stay = full['original'] - full['learned']
        votes[name] = dict(opposite=opposite, top1=full, lift=advance * 10 >= n,
                           retained=stay * 50 <= 4 * n,
                           assisted=(opposite['annotated'] - opposite['original']) * 10 >= n)
    return dict(domains=votes, opposite_pairs=n, top1_trials=n * 4,
                next_check=(sum(v['lift'] for v in votes.values()) >= 2
                            and all(v['retained'] for v in votes.values())),
                aided_check=sum(v['assisted'] for v in votes.values()) >= 2)
