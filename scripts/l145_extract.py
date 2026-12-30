"""Use a fixed teacher assignment while varying accessible query spans."""

import numpy as np

from l1_encode import check
from l143_phrases import tokens

MODES = ('normalized', 'own', 'union', 'other', 'random', 'short')


def spans(text, first, second, rng):
    words = tokens(text)
    own = [i for i, w in enumerate(words) if w in first]
    idx = np.sort(rng.choice(len(words), len(own), replace=False))
    take = [words[i] for i in own]
    choices = dict(normalized=words, own=take, short=take[:4],
                   union=[w for w in words if w in first or w in second],
                   other=[w for w in words if w not in first],
                   random=[words[i] for i in idx])
    return {k: ' '.join(v) for k, v in choices.items()}


def plan(titles, questions, peer, pair, sign, seed):
    rng = np.random.default_rng(seed)
    vocab = [set(tokens(v)) for v in titles]
    out = {k: [] for k in MODES}
    for a, (b, (i, j), y) in enumerate(zip(peer, pair, sign, strict=True)):
        first, second = (a, b) if y > 0 else (b, a)
        left = spans(questions[i], vocab[first], vocab[second], rng)
        right = spans(questions[j], vocab[second], vocab[first], rng)
        for k in MODES:
            out[k].append((left[k], right[k]))
    check(len(out['own']) == len(peer), 'Missing anchor')
    return out
