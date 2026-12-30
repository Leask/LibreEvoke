"""Private, score-independent role assignment for the T2 TRAIN study."""

from collections import Counter, defaultdict
from hashlib import sha256
from typing import NamedTuple

from l3_disclosure import Plan
from l3_supply import require
from l3_supply_run import encode


class Split(NamedTuple):
    fit: tuple[int, ...]
    depth: tuple[int, ...]
    general: tuple[int, ...]
    reserved: tuple[int, ...]


def rank(domain, *keys):
    return sha256(encode(['L3.1/train-a', domain, *keys])).digest()


def ordered(values, domain, *prefix):
    return sorted(values, key=lambda i: (rank(domain, *prefix, i), i))


def split(eligible, roots, fit_size=2048, general_size=2048):
    """Use all question roots, not populations restricted to eligible rows."""
    size = len(roots)
    singles = Counter(roots)
    require(len(set(eligible)) == len(eligible) and all(
        type(i) is int and 0 <= i < size and singles[roots[i]] == 1
        for i in eligible), 'Expected distinct singleton topics')
    require(0 < fit_size < len(eligible) and 0 < general_size <= size - len(eligible),
            'Panel sizes')
    panel = ordered(eligible, 'depth')
    used = {roots[i] for i in panel}
    other = (i for i, r in enumerate(roots) if r not in used)
    general = ordered(other, 'general')[:general_size]
    withheld = {roots[i] for i in general + panel[fit_size:]}
    require(withheld.isdisjoint(roots[i] for i in panel[:fit_size]), 'Role crossing')
    return Split(tuple(panel[:fit_size]), tuple(panel[fit_size:]),
                 tuple(general), tuple(sorted(withheld)))


def draw(i, topic, row, families):
    """Return None only for a priori insufficient pure support."""
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for p, grade in row:
        require(type(p) is int and p >= 0 and p not in seen
                and type(grade) is int and 0 <= grade <= 3, 'Judgment')
        groups[families.get(p, p)][grade].append(p)
        seen.add(p)
    pure = defaultdict(dict)
    for family, bucket in groups.items():
        if len(bucket) == 1:
            grade, members = next(iter(bucket.items()))
            pure[grade][family] = members
    picks = {}
    for grade, need in ((3, 3), (2, 3), (0, 1)):
        if len(pure[grade]) < need:
            return None
        keys = ordered(pure[grade], 'family', i, grade)[:need]
        picks[grade] = [ordered(pure[grade][k], 'member', i, grade, k)[0] for k in keys]
    high, low = picks[3], picks[2]
    shown = (high[0], low[0], high[1], low[1], picks[0][0])
    flips = tuple(bool(rank('side', i, j)[0] & 1) for j in range(3))
    return Plan(topic, shown, (high[2], low[2]), flips)


def signs(truth, ordinal):
    """The random control is independent of both true signs and orientation."""
    a, b = truth
    require(all(type(x) is int and abs(x) == 1 for x in truth), 'Signs')
    noise = tuple(1 if rank('noise', ordinal, j)[0] & 1 else -1 for j in range(2))
    return dict(blind=(0, 0), first=(a, 0), second=(0, b), both=(a, b), noise=noise)
