"""In-memory L3.7 replay witness. No runner, data discovery or resource admission."""

from hashlib import sha256

import numpy as np

from l3_train_audit import require
from l3_train_policy import SEEDS, held_policy
from l3_train_priority import EPS, replay, study


def verify_partition(data, previous, replayed):
    """Bind the priorities used for swaps to the pre-existing L3.2 digest."""
    scores, gaps, wins, scales, pilot = replayed
    seed = previous['seed']
    folds = np.split(np.random.default_rng(seed).permutation(len(data.w)), 4)
    require(np.array_equal(pilot, folds[0][:8]))
    require(scales == previous['scales'])
    digest = sha256()
    close_votes = 0
    for outer, ids in enumerate(folds):
        pick, old_scores, alpha = held_policy(data, folds, outer)
        require(alpha == scales[outer])
        require(old_scores.dtype == scores.dtype)
        require(old_scores.tobytes() == scores[ids].tobytes())
        for part in (ids, pick, scores[ids]):
            digest.update(part.tobytes())
        train = np.concatenate([part for i, part in enumerate(folds) if i != outer])
        margin = data.gap[train] @ [1., alpha]
        require(np.isfinite(margin).all())
        live = np.any(data.linear[train] != 0, axis=2)
        close_votes += int(np.count_nonzero(live & (abs(margin) < EPS)))
    require(digest.hexdigest() == previous['decision_sha256'])
    return close_votes


def exact_excess(totals, swaps):
    """Reconstitute twice the sum over swaps before testing positivity."""
    require(swaps == 2016 and len(totals) == len(SEEDS))
    numerator = 0
    for row in totals:
        best = row['best_safe'] * 2
        uniform = row['uniform'] * (2 * swaps)
        require(0 <= best <= 4096 and best == round(best))
        require(abs(uniform) <= 4096 * swaps)
        # At most 256 rounded means of <= 8. The propagated absolute
        # rounding bound here is < 1e-6 half-units, far below 1/2.
        require(abs(uniform - round(uniform)) < 1e-5)
        numerator += round(best) * swaps - round(uniform)
    return numerator


def witnessed_study(data, reference):
    """Use only after locked source(), parent verification and read_data()."""
    require(data.w.shape == (256, 64))
    require([part['seed'] for part in reference['partitions']] == list(SEEDS))
    digest = sha256()
    close_votes = []
    for previous in reference['partitions']:
        item = replay(data, previous['seed'])
        close_votes.append(verify_partition(data, previous, item))
        for array in item[:3]:
            digest.update(array.tobytes())
    # Keep the preregistered study and its eight-row pilot unmodified.
    result = study(data, reference)
    require(digest.hexdigest() == result['replay_sha256'])
    numerator = exact_excess(result['totals'], result['swaps_per_query'])
    require(abs(result['excess'] * 4032 - numerator) < 1e-4)
    hold = any(close_votes) or ((numerator > 0) != (result['excess'] > 0))
    return dict(
        original=result,
        decision_sha256=[part['decision_sha256'] for part in reference['partitions']],
        near_outer_fit_votes=close_votes,
        excess_numerator=numerator,
        excess_denominator=4032,
        decision='review_boundary' if hold else result['decision'],
    )
