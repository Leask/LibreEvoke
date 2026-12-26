"""Summarize L1.0 ranks without reselecting a model or mixture."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from l1_encode import digest, write_json
from l1_rank import ALPHAS, ARMS, METRICS, N, OLD, aggregate, comparison, panels
from ng85_data import DOMAINS, read, require
from ng88_math import check_rank


REFERENCES = '34bbb82d3758ee341aadee555647081de0bbd53f955b27176b86e917fa75f680'


def benefit(before, after):
    require(before['gold_ids'] == after['gold_ids'], 'positive IDs')
    ideal = sum(1 / math.log2(r + 1)
                for r in range(1, min(10, len(before['gold_ids'])) + 1))
    values = dict(promoted=0., displaced=0., reordered=0.,
                  entered=0, left=0, found100=0, lost100=0)
    for a, b in zip(before['gold_ranks'], after['gold_ranks'], strict=True):
        if a > 100 >= b:
            values['found100'] += 1
        if b > 100 >= a:
            values['lost100'] += 1
        if b <= 10 < a:
            values['promoted'] += 1 / math.log2(b + 1) / ideal
            values['entered'] += 1
        elif a <= 10 < b:
            values['displaced'] -= 1 / math.log2(a + 1) / ideal
            values['left'] += 1
        elif a <= 10 and b <= 10:
            values['reordered'] += (1 / math.log2(b + 1) - 1 / math.log2(a + 1)) / ideal
    delta = after['ndcg10'] - before['ndcg10']
    effect = sum(values[k] for k in ('promoted', 'displaced', 'reordered'))
    require(abs(effect - delta) < 1e-10, 'DCG decomposition')
    return dict(**values, delta=delta)


def compare_records(before, after, questions, panel):
    impacts = [benefit(a, b) for a, b in zip(before, after, strict=True)]
    out = comparison(before, after, questions, panel)
    out.update({k: sum(row[k] for row in impacts)
                for k in ('entered', 'left', 'found100', 'lost100')})
    out.update({k: sum(row[k] for row in impacts) / len(impacts)
                for k in ('promoted', 'displaced', 'reordered')})
    out['wins'] = sum(i['delta'] > 1e-12 for i in impacts)
    out['losses'] = sum(i['delta'] < -1e-12 for i in impacts)
    for subset in DOMAINS:
        out[subset] = float(np.mean([item['delta'] for item, idx in zip(impacts, panel)
                                     if questions[idx]['subset'] == subset]))
    return out


def extract(path, keys, qs, panel):
    series = {k: [] for k in keys}
    with path.open() as stream:
        for i, raw in zip(panel, stream, strict=True):
            record = json.loads(raw)
            require(record['query_index'] == i, 'row ID mismatch')
            if 'query_id' in record:
                require(record['query_id'] == qs[i]['query_id']
                        and record['subset'] == qs[i]['subset'], 'wrong query')
            for key, seq in series.items():
                item = record[key]
                check_rank(item, N)
                require(item['gold_ids'] == qs[i]['positives'], 'label mismatch')
                seq.append({k: item[k] for k in ('gold_ids', 'gold_ranks', 'ndcg10',
                                                 'recall10', 'recall100')})
    return series


def checked_ranks(path, qs, fit, val):
    receipt = read(path / 'complete.json')
    require(digest(path / 'ranks.jsonl') == receipt['ranks_sha256']
            and digest(path / 'fit.json') == receipt['fit_sha256'], 'receipt')
    config = read(path / 'fit.json')
    stats = receipt['stats']
    require(config['ids'] == fit and config['alpha'] == stats['alpha']
            and stats['alpha'] in ALPHAS, 'fit panel mismatch')
    sparse = 'semantic' in receipt['metrics']
    keys = {'semantic', 'calibrated', 'fixed'} if sparse else {'dense', 'bm25', 'dense_mix'}
    require(keys == set(receipt['metrics']) and stats.get('bad_rms', 0) == 0,
            'incomplete routes or invalid RMS')
    ranks = extract(path / 'ranks.jsonl', keys, qs, val)
    for key, values in ranks.items():
        logged = receipt['rows'][key]
        for item, row in zip(values, logged, strict=True):
            require(all(item[m] == row[m] for m in METRICS), 'rank summary drift')
        require(aggregate(logged, qs, val) == compress(receipt['metrics'][key]),
                'aggregate mismatch')
    if sparse and stats['alpha'] == 0:
        require(ranks['calibrated'] == ranks['semantic'], 'semantic endpoint')
    return receipt, ranks


def coverage(series):
    hit = [sum(r <= 1000 for r in row['gold_ranks']) for row in series]
    total = [len(row['gold_ids']) for row in series]
    return dict(cub1000_micro=sum(hit) / sum(total),
                cub1000_macro=float(np.mean(np.asarray(hit) / total)))


def compress(metrics):
    return {k: v for k, v in metrics.items() if k != 'compared_to'}


def review(base, prefix, delta, names):
    qs, fit, val = panels(base)
    require(digest(prefix / 'references.json') == REFERENCES, 'NG88 receipt')
    raw = read(prefix / 'references.json')
    stats = raw['stats']
    ref = raw['metrics']
    out = {}
    matched = extract(base / OLD / 'baseline-rank/rankings.jsonl',
                      ['dense', 'bm25'], qs, val)
    for label in ARMS:
        folder = base / OLD / ('rank-' + label)
        matched[label] = extract(folder / 'rankings.jsonl', ['hybrid'], qs, val)['hybrid']
    for k, v in matched.items():
        out[k] = dict(**compress(ref[k]), **coverage(v))
    out['dense_mix'] = compress(ref['dense_mix'])
    out['dense_mix']['alpha'] = raw['alpha']
    out['ng88_stats'] = {k: v['semantic_postings']
                         for k, v in stats.items() if k.startswith('rank-')}
    base_count = stats['rank-base-full']['semantic_postings']
    reference = ref['base-full']
    cutoff = reference['ndcg10'] + .8 * (ref['A-full']['ndcg10'] - reference['ndcg10'])
    out['cutoff'] = cutoff
    views = [('prefix', prefix, matched)]
    if delta:
        dense = delta / 'eval/dense'
        receipt, bench = checked_ranks(dense, qs, fit, val)
        for label, values in bench.items():
            out['original-' + label] = dict(**compress(receipt['metrics'][label]),
                                            **coverage(values))
        out['original-dense_mix']['alpha'] = receipt['stats']['alpha']
        views.append(('original', delta / 'eval', bench))
    for model in names:
        previous = {}
        for view, root, refs in views:
            for profile in ('full', 'compact'):
                path = root / model / profile
                item, ranks = checked_ranks(path, qs, fit, val)
                if item['stats']['alpha'] == 1:
                    require(ranks['calibrated'] == refs['bm25'], 'lexical endpoint')
                row = dict(stats=item['stats'])
                postings = row['stats']['semantic_postings']
                row['postings_ratio'] = postings / base_count
                for key, vals in ranks.items():
                    section = dict(**compress(item['metrics'][key]), **coverage(vals))
                    section['dense'] = compare_records(refs['dense'], vals, qs, val)
                    if key != 'semantic':
                        section['fusion'] = compare_records(ranks['semantic'], vals, qs, val)
                    if view == 'prefix':
                        section['base'] = compare_records(matched['base-full'], vals, qs, val)
                        previous[profile, key] = vals, item['stats']['alpha']
                        for field in ('mean', 'p95'):
                            section[field + '_ratio'] = (section['work'][field]
                                                       / reference['work'][field])
                        section['passes_legacy_screen'] = bool(
                            section['ndcg10'] >= cutoff
                            and section['base']['ndcg10']['descriptive_interval_95'][0] > 0
                            and section['recall100'] >= reference['recall100'] - .002
                            and row['postings_ratio'] <= 1.5
                            and all(section['work'][f] <= min(reference['work'][f] * 1.5,
                                                             ref['A-full']['work'][f] * .5)
                                    for f in ('mean', 'p95')))
                    elif (profile, key) in previous:
                        prior, mix = previous[profile, key]
                        section['view_change'] = dict(
                            **compare_records(prior, vals, qs, val),
                            rms_refit=key == 'fixed', grid_refit=key == 'calibrated',
                            alpha_changed=key == 'calibrated' and mix != item['stats']['alpha'])
                    row[key] = section
                out['-'.join([view, model, profile])] = row
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--delta', type=Path)
    parser.add_argument('--names', nargs='+', default=['sparseup', 'slideon'])
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.report, review(args.input, args.prefix, args.delta, args.names))
