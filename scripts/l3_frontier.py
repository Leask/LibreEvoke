"""L3.0 fixed-support audit. No inference-time candidate selection."""

import numpy as np
from scipy import sparse

from l3_challenges import boundary, credit
from l3_joint_margin import joint

EPS = 1.e-8
FAMILIES = ('Box', 'Simplex')
SYSTEMS = ('protect', 'judged', 'all')


def classify(result):
    limit = EPS + result.roundoff
    if result.lower > limit:
        return 'feasible'
    if result.upper < -limit:
        if result.individual > limit:
            return 'joint'
        return 'single' if result.individual < -limit else 'blocked_unknown'
    return 'unresolved'


def rank(scores, ids, grades, *, positive_only):
    pos, neg = ids[grades == 3], ids[grades == 1]
    pairs = scores[pos, None] - scores[neg]
    return np.array([credit(scores, pos, k, sparse=positive_only).sum() for k in (10, 100)]
                    + [.5 + .5 * np.sign(pairs).mean()])


def agreement(record, actual):
    np.testing.assert_allclose(np.asarray(record)[[0, 1, 3]], actual, rtol=0., atol=1.e-12)


def same_box(base, weights):
    """Shifts are centered, so a common translation may be removed."""
    if not (np.isfinite(weights).all() and weights.shape == base.shape and weights.min() > 0.
            and abs(weights.sum() - base.sum()) <= 1.e-10 * base.sum()
            and np.ptp(weights / base) <= .5 + 1.e-10):
        raise ValueError('Outside centered box')


class Topic:
    """A row per active key, retaining the original order of additions."""

    def __init__(self, postings, original, token, ids, grades):
        self.base = original[:len(token)]
        self.lex_weights = original[len(token):]
        if (postings.shape[0] != len(original) or not postings.has_canonical_format
                or not np.isfinite(original).all() or original.min() <= 0.
                or not np.isfinite(postings.data).all() or (postings.data <= 0.).any()):
            raise ValueError('Invalid combined support')
        same_box(self.base, token)
        self.postings = postings
        self.ids, self.grades = ids, grades
        self.token = token
        self.old = self.scores(token)
        self.lex = self.scores(np.zeros_like(token))
        self.semantic = self.scores(token, lexical=False)
        np.testing.assert_allclose(self.lex + self.semantic, self.old, atol=1.e-12, rtol=1.e-12)

    def scores(self, weights, lexical=True):
        w = np.r_[weights, self.lex_weights if lexical else np.zeros_like(self.lex_weights)]
        return (sparse.csr_matrix(w[None, :]) @ self.postings).toarray()[0]

    def rescan(self, values):
        pos = self.ids[self.grades == 3]
        out = dict(metrics=rank(values, self.ids, self.grades, positive_only=True).tolist())
        for k in (10, 100):
            old_floor = np.partition(self.old, -k)[-k]
            new_floor = np.partition(values, -k)[-k]
            new = (values >= new_floor) & (values > 0.)
            arrivals = new & ((self.old < old_floor) | (self.old <= 0.))
            arrivals[pos] = False
            out[str(k)] = dict(new_rivals=int(arrivals.sum()),
                               above=[int(np.sum(arrivals & (values > values[p]))) for p in pos],
                               credits=credit(values, pos, k, sparse=True).tolist())
        return out

    def solve(self, pairs, box):
        if not len(pairs):
            return dict(status='empty')
        a, b = pairs.T
        # Slice only the columns necessary to form the LP. Its witness
        # must then face the entire corpus, including replacement rivals.
        local, back = np.unique(pairs.ravel(), return_inverse=True)
        entries = self.postings[:len(self.base), local].toarray().T
        i, j = back.reshape(-1, 2).T
        d = entries[i] - entries[j]
        offsets = self.lex[a] - self.lex[b]
        np.testing.assert_allclose(offsets + d @ self.token, self.old[a] - self.old[b],
                                   rtol=1.e-12, atol=1.e-12)
        result = joint(self.base, d, offsets, box=box)
        if box:
            same_box(self.base, result.weights)
        status = classify(result)
        value = dict(status=status, lower=result.lower, upper=result.upper, single=result.individual,
                     roundoff=result.roundoff, weights=result.weights.tolist(), dual=result.mixture.tolist())
        if status == 'feasible':
            v = self.scores(result.weights)
            np.testing.assert_allclose(np.min(v[a] - v[b]), result.lower, atol=1.e-12, rtol=1.e-12)
            if not np.all(v[a] > v[b]):
                raise ArithmeticError('Failed to replay feasible margin')
            value['rescan'] = self.rescan(v)
        return value


def systems(topic, challenge, cache):
    results = {}
    p, h, u = challenge.protect, challenge.human, challenge.unjudged
    if len(p) and not np.all(topic.old[p[:, 0]] - topic.old[p[:, 1]] > 1.e-10):
        raise ArithmeticError('Original strict wins changed')
    for system, new in zip(SYSTEMS, (h[:0], h, np.vstack((h, u))), strict=True):
        active = np.unique(new[:, 0])
        pairs = np.vstack((p, new))
        key = pairs.tobytes()
        if key not in cache:
            cases = {f: topic.solve(pairs, box=f == 'Box') for f in FAMILIES}
            if len(pairs) and cases['Box']['lower'] > cases['Simplex']['upper'] + EPS:
                raise ArithmeticError('Inconsistent nested bounds')
            cache[key] = cases
        cases = cache[key]
        if not len(new) and len(p):
            floor = np.min(topic.old[p[:, 0]] - topic.old[p[:, 1]])
            if any(v['upper'] + v['roundoff'] + 1.e-12 < floor for v in cases.values()):
                raise ArithmeticError('Control upper bound below known witness')
        # A hard positive must not label its siblings individually blocked.
        children = {}
        for pos in active:
            own = np.vstack((p, new[new[:, 0] == pos]))
            subkey = own.tobytes()
            if subkey not in cache:
                cache[subkey] = {f: topic.solve(own, box=f == 'Box') for f in FAMILIES}
            children[str(pos)] = cache[subkey]
        results[system] = dict(pairs=pairs.tolist(), active=active.tolist(), cases=cases, children=children)
    return results


def audit(topic, cosine, scale, saved, slots, clipped, multiple):
    """Reconstruct per-hit credits for both predeclared comparisons."""
    ids, grades = topic.ids, topic.grades
    if (not np.isfinite(scale) or scale <= 0. or cosine.shape != topic.old.shape
            or slots.shape != cosine.shape or clipped.shape != cosine.shape):
        raise ValueError('Misaligned corpus')
    arms = dict(Token=topic.old, Hybrid=topic.scores(topic.base), WeMM=cosine,
                WeMM_BM25=cosine + scale * topic.lex)
    for key, scores in arms.items():
        agreement(saved[key], rank(scores, ids, grades, positive_only=key in ('Token', 'Hybrid')))
    pos = ids[grades == 3]
    support = (topic.semantic[pos] > 0.).astype(int) + 2 * (topic.lex[pos] > 0.)
    result = dict(positives=pos.tolist(), support=support.tolist(), clipped=clipped[pos].tolist(),
                  repeated=multiple[slots[pos]].tolist(), visits=topic.postings.nnz,
                  token=np.asarray(saved['Token'])[[0, 1, 3]].tolist())
    cache = {}
    for k, col in [(10, 0), (100, 1)]:
        by_arm = {}
        for dense, student in [('WeMM', 'Token'), ('WeMM_BM25', 'Hybrid')]:
            c = boundary(arms[dense], arms[student], ids, grades, k)
            np.testing.assert_allclose(c.change.sum(), saved[dense][col] - saved[student][col],
                                       atol=1.e-12, rtol=0.)
            ledger = dict(change=c.change.tolist(), judged=c.human.tolist(), unjudged=c.unjudged.tolist())
            if student == 'Token':
                ledger['systems'] = systems(topic, c, cache)
            by_arm[student] = ledger
        result[str(k)] = by_arm
    return result
