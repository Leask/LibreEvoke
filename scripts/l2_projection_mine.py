"""Mine training-only slates with article-safe fold exclusion."""

import gzip
import json

import numpy as np

from l1_encode import check
from l2_evidence_supply import norm
from l2_fiqa_run import parent
from l2_projection_reduce import fingerprint
from l2_projection_trace import FOLDS
from l2_sw_supply import article
from l2_teacher_panel import SOURCE

ARMS = ('Bank', 'Head', 'Band')


def deny_keys(folder):
    """Blind passage embargo only; never use any non-FIT grade."""
    fit = set(json.loads((folder / 'roles.json').read_text())['sets']['fit'])
    denied = set()
    with (folder / 'qrels.tsv').open(encoding='utf8') as links:
        for line in links:
            qid, _, key, _ = line.split()
            if qid not in fit:
                denied.add(key)
    return denied


def aliases(key, title, body):
    yield ('page', article(key))
    for kind, text in (('title', title), ('body', body)):
        name = norm(text)
        if name:
            yield kind, name


def embargo(records, denied, masks, size):
    """One bit per held side. Preserve exact same-kind aliases as L2.66."""
    blocked = {}
    count = 0
    for j, (key, title, body) in enumerate(records()):
        mask = 31 if key in denied else masks.get(j, 0)
        count += int(key in denied)
        if mask:
            for a in aliases(key, title, body):
                blocked[a] = blocked.get(a, 0) | mask
    check(count == len(denied) and j + 1 == size, 'Embargo source')
    bits = np.zeros(size, dtype='u1')
    for j, doc in enumerate(records()):
        for a in aliases(*doc):
            bits[j] |= blocked.get(a, 0)
    return bits


def safety(texts, data, fold, size):
    folder, _ = parent('j6611', SOURCE)

    def records():
        with gzip.open(folder / 'docs.jsonl.gz', 'rb') as src:
            for line in src:
                d = json.loads(line)
                yield d['docid'], d['title'], d['text']

    masks = {}
    seen = {}
    for i, text in enumerate(texts):
        side = int(fold[i])
        check(seen.setdefault(norm(text), side) == side, 'Question leak')
        own = data['docid'][data['take'][data['owner'] == i]]
        for j in own:
            check(masks.setdefault(j, 1 << side) == 1 << side, 'Shared judgment')
    bits = embargo(records, deny_keys(folder), masks, size)
    check(len(masks) == len(data['docid']) and all(bits[j] == bit for j, bit in masks.items()), 'Alias leak')
    return (bits[None, :] & (1 << np.arange(5)[:, None])) == 0


def shortlist(scores, allowed, own):
    """The original unfiltered rank defines the second band's center."""
    size = min(256, len(scores))
    while True:
        threshold = np.partition(scores, len(scores) - size)[len(scores) - size]
        ids = np.flatnonzero((scores >= threshold) & (scores > 0.))
        ids = ids[np.argsort(-scores[ids], kind='stable')]
        ok = allowed[:, ids] & ~np.isin(ids, own)[None, :]
        if ok.sum(1).min() >= 32:
            break
        check(size < len(scores) and threshold > 0., 'Insufficient support')
        size = min(2 * size, len(scores))
    head, band = [], []
    for row in ok:
        rank = np.flatnonzero(row)
        head.append(ids[rank[:32]])
        # At least 256 positions were inspected unless the list ended.
        near = rank[16:][np.argsort(abs(rank[16:] - 99), kind='stable')[:16]]
        band.append(ids[np.r_[rank[:16], near]])
    return np.stack(head), np.stack(band)


def mine(texts, data, scores):
    root, _ = parent('a7401', FOLDS)
    with np.load(root / 'weights.npz', allow_pickle=False) as z:
        fold = z['fold']
        check(len(fold) == len(scores) and set(fold) == set(range(5)), 'Folds')
        old = np.full((len(fold), 5, 32), -1, dtype='i8')
        for k in range(5):
            old[fold != k, k] = data['docid'][z['opponents_' + str(k)]]
    allowed = safety(texts, data, fold, scores.shape[1])
    sides = np.array([np.flatnonzero(np.arange(5) != k) for k in fold])
    arms = {k: np.empty((len(fold), 4, 32), dtype='i8') for k in ARMS}
    for i, (row, train) in enumerate(zip(scores, sides, strict=True)):
        own = data['docid'][data['take'][data['owner'] == i]]
        arms['Bank'][i] = old[i, train]
        arms['Head'][i], arms['Band'][i] = shortlist(row, allowed[train], own)
        for x in arms.values():
            selected = x[i]
            check(np.all(selected >= 0) and allowed[train[:, None], selected].all(), 'Held')
            check(not np.isin(selected, own).any() and (np.diff(np.sort(selected)) > 0).all(), 'Repeated')
    stats = {}
    for key, x in arms.items():
        used = np.unique(x)
        stats[key] = dict(sha=fingerprint([sides, x]), unique=len(used),
                          fresh=len(np.setdiff1d(used, data['docid'])),
                          new_fraction=float((~np.isin(x, data['docid'])).mean()))
    return arms, sides, allowed, stats
