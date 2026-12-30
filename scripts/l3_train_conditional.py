"""L3.14: separate joint relevance from conditional order in old FIT receipts."""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

from l3_supply import require
from l3_train_pairs import ARMS, SEEDS


REPORTS = Path(__file__).resolve().parents[1] / 'docs/research-sae/reports'
PINS = {
    'l3-1-first.json': '8a3cf260eae2ef0ecc2b38427111a7fec6f634a0a3fae9eaa818b171694c6494',
    'l3-12-gap.json': 'c61a654c0e683533af55710263b98acb91dfd1335d55c1bfd260491c6b057410',
}
TASK = 'a54d352f93e41cec8ab41a8bd313a596215e7434e9c2164ec82847f93b370194'
COUNTS = ('fine', 'coarse')


def archived(name):
    raw = (REPORTS / name).read_bytes()
    require(sha256(raw).hexdigest() == PINS[name], 'Report digest')
    return json.loads(raw)


def load():
    report = archived('l3-1-first.json')
    fit = report['fit']
    gap = archived('l3-12-gap.json')
    require(gap['input']['tc3101'] == fit['receipt_sha'] == TASK
            and fit['exit']['code'] == 0, 'FIT source')
    draw = report['draw']
    signed = Path(__file__).with_name('l3_train_draw.py').read_bytes()
    require(draw['receipt_sha'] == fit['receipt']['result']['draw']
            and sha256(signed).hexdigest() == draw['receipt']['code']['l3_train_draw.py'],
            'Direction source')
    for name in ('l3_order_signal.py', 'l3_anchor_loss.py', 'l3_train_learn.py',
                 'l3_train_fit.py', 'l3_train_eval.py'):
        source = Path(__file__).with_name(name).read_bytes()
        require(sha256(source).hexdigest() == fit['receipt']['code'][name], 'Source drift')
    return fit['receipt']['result'], gap['audit']


def softplus(x):
    return max(0., x) + math.log1p(math.exp(-abs(x)))


def conditional(center, margin):
    """Center of the two useful logits relative to zero; positive if 3 beats 2."""
    a, b = center + margin / 2., center - margin / 2.
    return softplus(softplus(b) - softplus(a))


def origin(start):
    """Identify the first moment and conditional CE only at shared logits."""
    require(abs(.5 * (start['first'] + start['second']) - start['matched']) < 1.e-11,
            'Unmatched origin')
    odd = start['first'] + start['second'] - 2. * start['blind']
    reverse = start['both'] - 2. * odd
    mu = -3. * odd
    k = 1.5 * (start['both'] - start['coarse'])
    excess = k - math.log(2.)
    result = dict(mean_log_odds=mu, reverse_full_loss=reverse,
                  conditional=k, excess=excess, derivative_at_zero=-.5 * mu)
    if excess > 1.e-10 and mu > 1.e-10:
        # RMS of each centered channel is one. K2,2 has largest eigenvalue
        # four and four edges, so E[x^2] <= 5 * (1+1)^2, K'' <= 5.
        low, high = mu / 10., .5 - excess / 5.
        require(low <= high, 'Incompatible with two normalized channels')
        result.update(scale_bracket=[low, high],
                      ce_at_low_upper=math.log(2.) - mu ** 2 / 40.,
                      scale_one_derivative_lower=excess)
    return result


def half_certificate(loss):
    """Jensen lower bound on conditional CE drop, not an observed gain."""
    return .5 * (loss - math.log(2.))


def half_score(value, anchor):
    """Analytic witness only: the anchor is not available at serving time."""
    # Inverse softplus after contracting toward the zero-grade logit.
    target = .5 * (softplus(value - anchor) + math.log(2.))
    return anchor + target + math.log(-math.expm1(-target))


def decompose(left, right):
    """Average two paths to isolate changes in margin versus common location."""
    u, d = left
    v, e = right
    old, new = conditional(u, d), conditional(v, e)
    gap = .5 * ((old - conditional(u, e)) + (conditional(v, d) - new))
    return dict(start=old, end=new, gap_drop=gap, center_drop=old - new - gap,
                logistic_drop=softplus(-d) - softplus(-e))


def changes(row, baseline):
    out = {}
    for key in COUNTS:
        r = row[key]
        delta = 1024 * (r['rate'] - baseline[key]['rate'])
        require(all(0 <= x <= 1024 and (2. * x).is_integer()
                    for x in (r['gain'], r['harm'], r['rate'] * 1024))
                and r['gain'] + r['harm'] <= 1024
                and delta == r['gain'] - r['harm'], 'Win count')
        out[key] = delta
    return out


def measure(row, baseline):
    guard = .5 * int(row['protect']) * row['drift_rms'] ** 2
    own = row['end'] - guard
    human_drop = baseline['true_loss'] - row['true_loss']
    loss_drop = row['start'] - own
    difference = human_drop - loss_drop
    entry = dict(human_drop=human_drop, own_drop=loss_drop, residual_drop=difference,
                 win_change=changes(row, baseline))
    if row['arm'] == 'both':
        require(abs(baseline['true_loss'] - row['start']) < 1.e-11
                and abs(own - row['true_loss']) < 1.e-11, 'Both identity')
    if row['arm'] == 'coarse':
        initial = baseline['true_loss'] - row['start']
        final = row['true_loss'] - own
        require(min(initial, final) >= 0. and human_drop > 0., 'Conditional range')
        entry['order'] = dict(
            per_pair_start=1.5 * initial, per_pair_end=1.5 * final,
            per_pair_drop=1.5 * difference, fraction=difference / human_drop,
            fine_gain=row['fine']['gain'], fine_harm=row['fine']['harm'],
            null_gap=1.5 * final - math.log(2.),
            fixed_order_drop_lower=half_certificate(1.5 * final))
    return entry


def verify(record, audit):
    keys = {f'{s}-{p}-{a}' for s in SEEDS for p in (0, 1) for a in ARMS}
    fits = record['fits']
    require(record['scope'] == 'T2 TRAIN fit only' and record['steps_per_fit'] == 64
            and set(fits) == keys == set(audit['traces']), 'Inventory')
    for key in sorted(keys):
        row, history = fits[key], audit['traces'][key]
        require(type(row['protect']) is bool
                and key == f"{row['seed']}-{int(row['protect'])}-{row['arm']}"
                and len(history) == 9 and history[0] == [row['start'], 0.]
                and history[-1] == [row['end'], row['norm']], 'Epoch mismatch')
    for arm in ARMS:
        require(len({v['start'] for v in fits.values() if v['arm'] == arm}) == 1, 'Start')
        for seed in SEEDS:
            raw, protected = (fits[f'{seed}-{p}-{arm}'] for p in (0, 1))
            pair = audit['pairs'][f'{seed}-{arm}']
            require(raw['true_loss'] - protected['true_loss'] == pair['human_drop']
                    and all(1024 * (protected[k]['rate'] - raw[k]['rate']) == pair[k]
                            for k in COUNTS), 'Guard contrast')


def analyze(record, audit):
    verify(record, audit)
    heads = {k: measure(v, record['baseline']) for k, v in sorted(record['fits'].items())}
    contrasts, groups = {}, {}
    for guard in (0, 1):
        rows = []
        for seed in SEEDS:
            prefix = f'{seed}-{guard}'
            both = heads[prefix + '-both']
            require(both['human_drop'] > 0., 'No both drop to compare')
            for arm in ARMS:
                row = heads[prefix + '-' + arm]
                row['relative_to_both'] = row['human_drop'] / both['human_drop']
                if arm in ('noise', 'blind'):
                    contrasts[prefix + '-' + arm] = dict(
                        both_advantage=both['human_drop'] - row['human_drop'],
                        **{k: both['win_change'][k] - row['win_change'][k] for k in COUNTS})
            rows.append(heads[prefix + '-coarse'])
        c = mean(r['own_drop'] for r in rows)
        h = mean(r['human_drop'] for r in rows)
        groups[str(guard)] = dict(
            mean_coarse_drop=c, mean_human_drop=h, coarse_share_of_mean=c / h,
            mean_conditional_drop=h - c, mean_per_pair_drop=1.5 * (h - c),
            mean_alternative_ratio=mean(r['relative_to_both'] for r in rows))
    cases = [v for v in heads.values() if 'order' in v]
    starts = {a: record['fits'][f'{SEEDS[0]}-0-{a}']['start'] for a in ARMS}
    return dict(
        common_origin=origin(starts),
        small_at_all_six=all(abs(r['order']['fraction']) < .1 for r in cases),
        alternative_at_all_six=all(r['relative_to_both'] >= .9 for r in cases),
        coarse_groups=groups, heads=heads, both_minus_control=contrasts)


if __name__ == '__main__':
    cases = {str(r): decompose((r / 2., r), (r / 2. + math.log(10.), r))
             for r in (math.log(2.), -math.log(2.))}
    print(json.dumps(dict(analysis=analyze(*load()), constructed=cases),
                     sort_keys=True, allow_nan=False))
