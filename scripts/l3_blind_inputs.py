"""Build one disclosure arm offline. Only the returned view may reach training."""

from typing import NamedTuple


class View(NamedTuple):
    query: bytes
    documents: tuple[bytes, bytes, bytes, bytes, bytes]
    directions: tuple[int, int]


def bits(values, n):
    if (type(values) is not tuple or len(values) != n
            or any(type(b) is not bool for b in values)):
        raise ValueError('Expected a fixed tuple of flags')


def present(query, documents, signs, flips, reveal):
    """Private preparation, not a training-time collator.

    Provide only final encoded input bytes: two distinct 3/2 pairs
    followed by an explicit zero. Positive signs favor the first item.
    Freeze three independent fair bits per topic before training (pair
    swap, left/right for each displayed pair). Reuse across arms and
    epochs. Reveal is in displayed coordinates. Never export the coins.
    """
    bits(flips, 3)
    bits(reveal, 2)
    if (type(documents) is not tuple or len(documents) != 5
            or any(type(x) is not bytes or not x for x in (query, *documents))
            or len(set(documents)) != 5):
        raise ValueError('Expected a query and five distinct document inputs')
    if (type(signs) is not tuple or len(signs) != 2
            or any(type(s) is not int or s not in (-1, 1) for s in signs)):
        raise ValueError('Expected two private directions')

    # Canonicalize by content alone, then orient independently. The same
    # random tape must give the same view after a source-order change.
    pairs = []
    for i, sign in enumerate(signs):
        a, b = documents[2 * i:2 * i + 2]
        if b < a:
            a, b, sign = b, a, -sign
        pairs.append((a, b, sign))
    pairs.sort(key=lambda pair: pair[:2], reverse=flips[0])
    shown, directions = [], []
    for j, (a, b, sign) in enumerate(pairs):
        if flips[1 + j]:
            a, b, sign = b, a, -sign
        shown.extend((a, b))
        directions.append(sign if reveal[j] else 0)
    return View(query, (*shown, documents[4]), tuple(directions))
