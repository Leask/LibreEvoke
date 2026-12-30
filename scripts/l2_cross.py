"""L2.10a: disjoint third-party panels and two-query interaction audit."""

import numpy as np

from l2_metrics import delta


def plan(top, lexical, blocks, n, anchors=256):
    """No judgments or teacher input. Cache top-list ranks by document."""
    if (top.ndim != 2 or top.shape != lexical.shape or top.shape[1] < 8
            or blocks.shape != (len(top), 2) or not 0 < anchors < len(top)
            or top.dtype.kind not in 'iu' or top.min() < 0 or top.max() >= n):
        raise ValueError('Panel')
    matches = [{} for _ in range(n)]
    for i, row in enumerate(top):
        a, b = blocks[i]
        if (not 0 <= a < b <= n or len(set(row)) != len(row)
                or ((row >= a) & (row < b)).any()):
            raise ValueError('Bad rank list')
        if i >= anchors:
            for r, doc in enumerate(row):
                matches[doc][i] = r

    pairs, used, taken = [], set(), set()
    for i in range(anchors):
        candidates = {}
        for r, doc in enumerate(top[i]):
            if doc in used:
                continue
            for j, s in matches[doc].items():
                if j not in taken:
                    candidates.setdefault(j, []).append((max(r, s), r + s, doc, r, s))
        for j in sorted(candidates, key=lambda k: (-len(candidates[k]), k)):
            if len(candidates[j]) < 8:
                break
            pick = sorted(candidates[j])[:8]
            if not any(lexical[i, r] and lexical[j, s] for _, _, _, r, s in pick):
                continue
            ids = [v[2] for v in pick]
            pairs.append([i, j, *ids])
            taken.add(j)
            used.update(ids)
            break
    local = np.asarray(pairs, dtype=int).reshape(-1, 10)
    rng = np.random.default_rng(210001)
    partners = rng.permutation(np.arange(anchors, len(top)))[:len(local)]

    def uniform(other):
        panel = local.copy()
        panel[:, 1] = other
        free = np.ones(n, dtype=bool)
        for group in panel:
            allowed = free.copy()
            for a, b in blocks[group[:2]]:
                allowed[a:b] = False
            group[2:] = rng.choice(np.flatnonzero(allowed), 8, replace=False)
            free[group[2:]] = False
        return panel

    return dict(local=local, uniform=uniform(partners), conditional=uniform(local[:, 1]))


def center(matrix):
    difference = matrix[:, 0] - matrix[:, 1]
    return difference - difference.mean(1, keepdims=True)


def switches(teacher, hybrid, popular):
    if (teacher.shape != hybrid.shape or hybrid.shape[1:] != (2, 8)
            or popular.shape != (len(hybrid), 8)
            or not np.isfinite(teacher).all() or not np.isfinite(hybrid).all()):
        raise ValueError('Bad scores')
    i, j = np.triu_indices(8, 1)
    t = teacher[:, :, i] - teacher[:, :, j]
    s = hybrid[:, :, i] - hybrid[:, :, j]
    opposite = t[:, 0] * t[:, 1] < 0
    clear = opposite & (np.abs(t) >= .01).all(1)
    missed = clear & (s * t <= 0).any(1)
    cold = missed & ~(popular[:, i] | popular[:, j])
    return dict(opposite=opposite.sum(1), clear=clear.sum(1), misses=missed.sum(1),
                cold=cold.sum(1), teacher_ties=(t == 0).sum((1, 2)),
                student_ties=(s == 0).sum((1, 2)))


def shuffled(residual):
    return np.random.default_rng(210002).permuted(residual, axis=1)


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / norm) if norm else 0.


def assess(arms, human):
    local = arms['local']
    n = len(human)
    if any(len(row['r']) != n for row in arms.values()):
        raise ValueError('Broken pairing')
    r = local['r']
    noise = shuffled(r)
    changed = np.sqrt(np.mean((r - noise) ** 2, axis=1)) > .01
    similarity = cosine(r, noise)
    stats = {}
    for name, values in arms.items():
        stats[name] = {}
        for panel, keep in [('all', np.ones(n, dtype=bool)), ('c01', human)]:
            counts = {k: int(v[keep].sum()) for k, v in values.items() if k != 'r'}
            energy = float(np.square(values['r'][keep]).mean()) if keep.any() else None
            stats[name][panel] = dict(
                **counts, mean_energy=energy, groups=int(keep.sum()),
                with_miss=int(np.count_nonzero(values['misses'][keep])),
                with_cold=int(np.count_nonzero(values['cold'][keep])))
    effects = {name: delta(local['misses'] / 28, values['misses'] / 28) if n else None
               for name, values in arms.items() if name != 'local'}
    ref = effects['uniform']
    checks = dict(anchors=n >= 96, replay=int(human.sum()) >= 64,
                  replay_misses=stats['local']['c01']['with_miss'] >= 64,
                  tail=n > 0 and 2 * stats['local']['all']['with_cold'] >= n,
                  decorrelated=abs(similarity) <= .2, changed=int(changed[human].sum()) >= 64,
                  concentration=bool(n and ref['mean'] >= .02 and ref['ci'][0] > 0))
    return dict(stats=stats, effects=effects, cosine=similarity,
                changed=int(changed.sum()), replay_changed=int(changed[human].sum()),
                checks=checks, advance=all(checks.values()))
