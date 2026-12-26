"""L1.0: audit NG88 and compare frozen models on the identical background."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import INPUTS, MODELS, SHARD, bind, digest, write_json
from ng85_data import DOMAINS, read, require, rows
from ng88_math import (audit_scores, check_rank, distribution, normalize,
                       normalized_query, paired, prune, ranked, score)

N = 290609
DATA = 'NG-0085/student-ab-v4'
OLD = 'NG-0088/full-background-v1'
ANCHOR = 'ba9bd659611f666ef4e0b641051cc911947ab9d6fa2983e75d7cc1aa16dabe60'
ALPHAS = (0., .1, .25, .5, .75, .9, 1.)
METRICS = ('ndcg10', 'recall10', 'recall100')
ARMS = ('base-full', 'A-full', 'A-compact', 'B-full', 'B-compact')


def panels(base):
    for name, sha in INPUTS.items():
        require(digest(base / name) == sha, name)
    meta = base / OLD / 'inputs.json'
    require(digest(meta) == ANCHOR, 'historical input identity')
    identity = read(meta)
    query = rows(base / 'queries.jsonl')
    require(len({x['query_id'] for x in query}) == 18432, 'query identity')
    require(Counter(r['split'] for r in query) == dict(fit=16384, validation=2048),
            'unexpected split')
    sel = base / OLD / 'selection.json'
    require(digest(sel) == identity['source']['selection.json'], 'panel')
    chosen = read(sel)
    val, fit = chosen['validation'], chosen['calibration']
    require(val == [i for i, q in enumerate(query) if q['split'] == 'validation'],
            'validation order')
    require(len(set(fit)) == 128 and all(query[i]['split'] == 'fit' for i in fit),
            'calibration leakage')
    for part, n in ((fit, 32), (val, 512)):
        require(Counter(query[i]['subset'] for i in part) == dict.fromkeys(DOMAINS, n),
                'panel balance')
    parent = base / 'NG-0087/clean-base-ab-v1/inputs.json'
    require(digest(parent) == '27d5965fc24524ca6ab90c7bcf60d10b931d029aaa9f8357990e646296f7b361',
            'NG87 parent')
    require(fit == [i for i in read(parent)['endpoint_panel'] if query[i]['split'] == 'fit'],
            'changed calibration panel')
    return query, fit, val


def select(grid):
    means = np.asarray(grid, dtype=np.float64).mean(axis=0)
    require(means.shape == (len(ALPHAS), 2) and np.isfinite(means).all(), 'grid')
    pos = max(range(len(ALPHAS)), key=lambda i: (*means[i], -ALPHAS[i]))
    return ALPHAS[pos], means.tolist()


def measure(entry, truth, size=N):
    require(entry['gold_ids'] == truth, 'gold mismatch')
    check_rank(entry, size)
    return {m: entry[m] for m in METRICS}


def audit(base, output):
    queries, fit, val = panels(base)
    references = {}
    stats = {}
    for arm in ('baseline-calibrate', 'baseline-rank', *('rank-' + a for a in ARMS)):
        path = base / OLD / arm
        seal = read(path / 'complete.json')
        require(seal['passed'], arm)
        for f in ('rankings.jsonl', 'results.json'):
            require(digest(path / f) == seal['files'][f], f)
        stats[arm] = read(path / 'results.json')
        panel = fit if arm == 'baseline-calibrate' else val
        chart = []
        series = {}
        with (path / 'rankings.jsonl').open() as stream:
            for i, line in zip(panel, stream, strict=True):
                x = json.loads(line)
                q = queries[i]
                require((x['query_index'], x['query_id'], x['subset'])
                        == (i, q['query_id'], q['subset']), 'reference order')
                if arm.startswith('baseline'):
                    values = {k: measure(v, q['positives'])
                              for k, v in x['mixtures'].items()}
                    if panel is fit:
                        chart.append([[values[str(a)][k] for k in ('ndcg10', 'recall100')]
                                      for a in ALPHAS])
                        continue
                    series.setdefault('dense_mix', []).append(values[str(alpha)])
                    for key in ('dense', 'bm25'):
                        series.setdefault(key, []).append(measure(x[key], q['positives']))
                else:
                    require(x['semantic_df_work'] + x['lexical_df_work']
                            == x['combined_df_work'], 'DF accounting')
                    for key in ('hybrid', 'semantic'):
                        item = measure(x[key], q['positives'])
                        field = 'combined' if key == 'hybrid' else 'semantic'
                        item['work'] = x[field + '_df_work']
                        item['union'] = x[field + '_union_documents']
                        label = arm[5:] + ('' if key == 'hybrid' else '-semantic')
                        series.setdefault(label, []).append(item)
        if panel is fit:
            alpha, grid = select(chart)
            require(alpha == stats[arm]['alpha'], 'archived alpha selection')
        references.update(series)
    summary = {label: aggregate(series, queries, val)
               for label, series in references.items()}
    require(abs(summary['base-full']['ndcg10'] - .661001) < 5.1e-7,
            'unexpected baseline')
    report = dict(alpha=alpha, grid=grid, metrics=summary, stats=stats, rows=references)
    write_json(output / 'references.json', report)
    print('audited', len(references), 'series, dense alpha', alpha, flush=True)


def aggregate(series, queries, val):
    domains = np.asarray([queries[i]['subset'] for i in val])
    require(len(series) == len(domains), 'unpaired series')
    scores = np.asarray([[entry[m] for m in METRICS] for entry in series])
    per = {d: dict(zip(METRICS, scores[domains == d].mean(axis=0).tolist()))
           for d in DOMAINS}
    result = dict(zip(METRICS, scores.mean(axis=0).tolist()))
    result['domains'] = per
    for key in ('work', 'union'):
        if key in series[0]:
            result[key] = distribution([r[key] for r in series])
    return result


def comparison(left, right, queries, val):
    domains = [queries[i]['subset'] for i in val]
    return {key: paired([row[key] for row in left], [row[key] for row in right],
                        domains, seed=seed)
            for key, seed in [('ndcg10', 88001), ('recall100', 88002)]}


def lexical(base):
    deps = read(base / OLD / 'inputs.json')['dependencies']
    items = []
    for file in ('bm25.npz', 'lexical-queries.npz'):
        name = DATA + '/bank/' + file
        require(digest(base / name) == deps[name], 'BM25 digest')
        items.append(sparse.load_npz(base / name))
    docs, queries = items
    require(docs.shape[0] == N and queries.shape == (18432, docs.shape[1]),
            'BM25 matrix dimensions')
    return docs.tocsc(), queries.tocsr()


def encoded(path, role, count, expected):
    identity = read(path / 'identity.json')
    require(identity['inputs'] == INPUTS and identity['model'] == MODELS[expected],
            'unexpected model or text')
    report = read(path / 'complete.json')
    matrices = []
    for idx, info in enumerate(report[role]):
        file = path / f'{role}-{idx * SHARD:06d}.npz'
        require(info['file'] == file.name and digest(file) == info['sha256'],
                'shard receipt')
        matrix = sparse.load_npz(file)
        require(matrix.shape[0] == min(SHARD, count - idx * SHARD)
                and matrix.nnz == info['nnz'], 'shard size')
        matrices.append(matrix)
    mat = sparse.vstack(matrices, format='csr')
    require(mat.shape[0] == count, 'incomplete encoding')
    return mat


def with_cost(ranking, work, union):
    return dict(**{k: ranking[k] for k in METRICS}, work=work, union=union)


def calibrate(indices, get_scores, queries):
    grid = []
    for index in indices:
        sem, lex, _, _ = get_scores(index)
        ns, nl = normalize(sem), normalize(lex)
        metrics = [ranked((1 - a) * ns + a * nl, queries[index]['positives'])
                   for a in ALPHAS]
        grid.append([[m['ndcg10'], m['recall100']] for m in metrics])
    return select(grid)


def fit_rms(docs, questions):
    # A deployment-shaped diagnostic: no vocabulary or RMS borrowed from NG3.
    # Use each declared fit candidate or known positive document exactly once.
    fit_docs = sorted({i for q in questions if q['split'] == 'fit'
                       for i in (q['document_ids'] or []) + q['positives']})
    require(fit_docs, 'no fit documents')
    sums = np.zeros(docs.shape[1], dtype=np.float64)
    for start in range(0, len(fit_docs), 4096):
        matrix = docs[fit_docs[start:start + 4096]]
        sums += np.bincount(matrix.indices, weights=matrix.data.astype(float) ** 2,
                            minlength=len(sums))
    return np.sqrt(sums / len(fit_docs)).astype(np.float32), len(fit_docs)


def rank_sparse(out, queries, fit, val, docs, raw, lexical_pair, compact):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    ld, lq = lexical_pair
    lex_rows = ld.tocsr()
    sd = prune(docs, 384 if compact else None)
    sq = prune(raw, 64 if compact else None)
    rms, nrms = fit_rms(sd, queries)
    stats = dict(semantic_postings=int(sd.nnz), lexical_postings=int(ld.nnz),
                 document_nnz=distribution(np.diff(sd.indptr)), fit_docs=nrms,
                 document_df=distribution(np.bincount(sd.indices, minlength=sd.shape[1])),
                 query_nnz=distribution(np.diff(sq.indptr)[val]), rows=len(val))
    # A zero normalizer disqualifies the RMS route, not the native dot product.
    ids = fit + val
    norms = np.asarray(sq[ids] @ rms).ravel()
    stats['bad_rms'] = int(np.count_nonzero((norms <= 0) | ~np.isfinite(norms)))
    fixed = None if stats['bad_rms'] else normalized_query(sq[ids], rms, None)
    matrix = sd.tocsc()

    def get_scores(i):
        sem, sw = score(matrix, sq[i])
        lex, lw = score(ld, lq[i])
        return sem, lex, sw, lw

    alpha, grid = calibrate(fit, get_scores, queries)
    write_json(out / 'fit.json', dict(alpha=alpha, grid=grid, ids=fit))
    print(out, 'TRAIN alpha', alpha, 'invalid RMS', stats['bad_rms'], flush=True)
    series = {'semantic': [], 'calibrated': []}
    if fixed is not None:
        series['fixed'] = []
    max_error = 0.
    with (out / 'ranks.jsonl').open('x') as stream:
        for n, idx in enumerate(val):
            sem, lex, sw, lw = get_scores(idx)
            question = queries[idx]
            gold = question['positives']
            pure = ranked(sem, gold)
            fused = ranked((1 - alpha) * normalize(sem) + alpha * normalize(lex), gold)
            hits = sem > 0
            both = hits | (lex > 0)
            work = (sw if alpha < 1 else 0) + (lw if alpha > 0 else 0)
            active = hits if alpha == 0 else (lex > 0 if alpha == 1 else both)
            series['semantic'].append(with_cost(pure, sw, int(hits.sum())))
            series['calibrated'].append(with_cost(fused, work, int(active.sum())))
            records = dict(semantic=pure, calibrated=fused)
            if fixed is not None:
                adjusted, _ = score(matrix, fixed[len(fit) + n])
                item = ranked(adjusted + lex, gold)
                series['fixed'].append(with_cost(item, sw + lw, int(both.sum())))
                records['fixed'] = item
            selected = set(gold)
            for entry in records.values():
                check_rank(entry, N)
                selected.update(entry['top100'])
            # Audit against CSR rows, independently of the CSC scoring path.
            picks = sorted(selected)
            max_error = max(max_error, audit_scores(sd, sq[idx], sem, picks),
                            audit_scores(lex_rows,
                                         lq[idx], lex, picks))
            stream.write(json.dumps(dict(
                query_index=idx, query_id=question['query_id'], subset=question['subset'],
                semantic_df=sw, lexical_df=lw, **records), allow_nan=False) + '\n')
            if (n + 1) % 256 == 0:
                print(out, n + 1, 'ranked', round(time.monotonic() - started, 1),
                      's', flush=True)
    stats.update(alpha=alpha, selected_max_error=max_error,
                 seconds=time.monotonic() - started)
    return stats, series


def summarize(out, stats, series, queries, val, benchmarks):
    metrics = {}
    for name, values in series.items():
        summary = aggregate(values, queries, val)
        summary['compared_to'] = {
            k: comparison(benchmarks[k], values, queries, val)
            for k in ('base-full', 'B-compact', 'dense', 'bm25') if k in benchmarks
        }
        metrics[name] = summary
        print(out, name, summary['ndcg10'], summary['recall100'], flush=True)
    write_json(out / 'complete.json', dict(
        stats=stats, metrics=metrics, rows=series,
        ranks_sha256=digest(out / 'ranks.jsonl'), fit_sha256=digest(out / 'fit.json')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['audit', *MODELS])
    for key in ('input', 'encoded', 'output'):
        p.add_argument('--' + key, type=Path, required=key != 'encoded')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == 'audit':
        audit(args.input, args.output)
        return
    queries, fit, val = panels(args.input)
    name = args.action
    model = args.encoded / name
    docs = encoded(model, 'document', N, name)
    raw = encoded(model, 'query', len(queries), name)
    matrices = lexical(args.input)
    anchors = read(args.output / 'references.json')['rows']
    for profile in ('full', 'compact'):
        out = args.output / name / profile
        out.mkdir(parents=True, exist_ok=True)
        bind(out / 'identity.json', dict(
            encoder=digest(model / 'complete.json'), inputs=ANCHOR,
            source=digest(Path(__file__)), profile=profile, locked_test=False))
        if (out / 'complete.json').exists():
            require(read(out / 'complete.json')['ranks_sha256'] ==
                    digest(out / 'ranks.jsonl'), 'invalid completed ranks')
            continue
        stats, series = rank_sparse(out, queries, fit, val, docs, raw,
                                    matrices, profile == 'compact')
        summarize(out, stats, series, queries, val, anchors)


if __name__ == '__main__':
    main()
