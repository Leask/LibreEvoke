"""Read-only spectrum of the existing L3.1 TRAIN heads. No examples or labels."""

from base64 import b64decode
from itertools import combinations
import json
import math
import sys

import numpy as np

from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_audit import PINS
from l3_train_heads import LEARNED, validate
from l3_train_pairs import ARMS, SEEDS


EXIT = '1733716ff676e6b4466881f0a6689b8ea8f09109ae9f9655b1226f847674263c'
PAIRS = tuple(combinations(range(len(SEEDS)), 2))


def unpack(packet):
    """Only accept the independently pinned completed run, not archive extracts."""
    raw = b64decode(packet['receipt'], validate=True)
    final = b64decode(packet['exit'], validate=True)
    pin = PINS['tc3101']
    require(sha(raw) == packet['done'] == pin and sha(final) == EXIT, 'Receipt pins')
    status = json.loads(final)
    receipt = json.loads(raw)
    require(receipt['run'] == status['run'] == 'tc3101'
            and status['log_sha256'] == packet['log'] and status['cause'] is None
            and status['code'] == 0 and status['package'] == receipt['package'], 'Terminal')
    files = packet['files']
    require(set(files) == {k + '.npy' for k in LEARNED}, 'Parameter set')
    return validate(receipt['result'], lambda k: b64decode(files[k], validate=True)).weights


def power(x):
    return float(np.sum(x * x, dtype=np.float64))


def ratio(x, y):
    return x / y if y else None


def cosine(x, y):
    return ratio(float(np.sum(x * y)), math.sqrt(power(x) * power(y)))


def relative(x, y):
    return ratio(math.sqrt(power(x)), math.sqrt(power(y)))


def spectrum(x):
    s = np.linalg.svd(x, compute_uv=False)
    sq = s * s
    total = power(x)
    require(0 < s[0] <= .25 + 1e-12 and math.isclose(
        total, math.fsum(sq), rel_tol=1e-10, abs_tol=1e-12), 'Singular mass')
    hit = abs(s - .25) <= 1e-10
    return dict(capped=int(hit.sum()), fraction=float(sq[hit].sum() / total),
                stable_rank=float(total / sq[0]),
                rank90=1 + int(np.searchsorted(sq.cumsum(), .90 * total)))


def contrast(d, blind):
    fractions = [relative(x, b) for x, b in zip(d, blind, strict=True)]
    return dict(cosines=[cosine(d[i], d[j]) for i, j in PAIRS],
                coherence=ratio(len(d) * power(d.mean(axis=0)), power(d)),
                relative=fractions, mean_relative=math.fsum(fractions) / len(d))


def summarize(weights):
    require(weights.shape == (len(LEARNED), 128, 128) and weights.dtype == np.float64
            and np.isfinite(weights).all(), 'Parameter shape')
    heads = dict(zip(LEARNED, weights, strict=True))
    spectra = {name: spectrum(w) for name, w in heads.items()}
    groups, margins, residuals = {}, [], []
    for protect in (0, 1):
        bank = {a: np.stack([heads[f'{s}-{protect}-{a}'] for s in SEEDS]) for a in ARMS}
        blind = bank['blind']
        delta = {a: w - blind for a, w in bank.items() if a != 'blind'}
        changes = {a: contrast(d, blind) for a, d in delta.items()}
        compared = [a - b if a is not None and b is not None else None
                    for a, b in zip(changes['both']['cosines'], changes['noise']['cosines'],
                                    strict=True)]
        margins.extend(compared)
        details = []
        for i, seed in enumerate(SEEDS):
            d = delta['both'][i]
            combined = delta['first'][i] + delta['second'][i]
            residual = relative(d - combined, d)
            residuals.append(residual)
            details.append(dict(seed=seed, superposition_cosine=cosine(d, combined),
                                residual=residual, matched=relative(d - delta['matched'][i], d),
                                guard=relative(heads[f'{seed}-1-both'] - heads[f'{seed}-0-both'], d)))
        groups[str(protect)] = dict(contrasts=changes, comparisons=details, margins=compared)
    return dict(spectra=spectra, groups=groups,
                pairs=[[SEEDS[i], SEEDS[j]] for i, j in PAIRS],
                majority_count=all(s['capped'] >= 64 for s in spectra.values()),
                majority_mass=all(s['fraction'] >= .5 for s in spectra.values()),
                stronger=all(v is not None and v > 0 for v in margins),
                additive=all(v is not None and v <= .25 for v in residuals))


if __name__ == '__main__':
    data = sys.stdin.buffer.read(8 * 2**20 + 1)
    require(len(data) <= 8 * 2**20, 'Stream budget')
    print(encode(summarize(unpack(json.loads(data)))).decode())
