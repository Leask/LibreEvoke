"""Query deletion targets. Spans refer to content in the stripped original."""

import numpy as np


def spans(text, offsets, special, rng):
    if text != text.strip() or len(offsets) != len(special):
        raise ValueError('Unaligned content')
    valid = []
    for i, ((a, b), skip) in enumerate(zip(offsets, special, strict=True)):
        if not 0 <= a <= b <= len(text):
            raise ValueError('Offset outside source')
        if not skip and b > a:
            valid.append((i, a, b))
    result, seen = [], {text, ''}
    for i, a, b in valid:
        if i == 0 or not any(c.isalnum() for c in text[a:b]):
            continue
        if any(j != i and lo < b and hi > a for j, lo, hi in valid):
            continue
        edit = (text[:a] + text[b:]).strip()
        if edit not in seen:
            # The mSlideOn role marker is inserted after the leading special.
            result.append((i + 1, a, b, edit))
            seen.add(edit)
    if len(result) > 6:
        result = [result[i] for i in sorted(rng.choice(len(result), 6, replace=False))]
    return result if len(result) >= 2 else []


def interaction(x):
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError('Need finite positions by titles')
    z = x.astype(float)
    return z - z.mean(1, keepdims=True) - z.mean(0, keepdims=True) + z.mean()


def assemble(items, edits, docs, dimension):
    if not items:
        return np.empty((0, len(docs)), dtype=float)
    vec = np.stack([edits[text] for _, _, _, text in items]).astype(float)
    if (docs.shape[1] != dimension or vec.shape != (len(items), dimension)
            or not np.allclose(np.linalg.norm(vec, axis=1), 1., atol=1.e-5)):
        raise ValueError('Teacher batch drift')
    return interaction(-(vec @ docs.astype(float).T))
