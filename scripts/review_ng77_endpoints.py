"""Recompute NG77 TRAIN-only endpoint metrics against pre-training gates.

No optimizer or model inference. Confidence intervals are conditional on one
initialization/order and exposed TRAIN queries, not independent generalization.
"""

from collections import defaultdict

import numpy as np
from scipy import sparse

import analyze_ng66_learning_curves as metrics
import ng71_execution as execution
import ng71_observation as observation
import ng77_pilot as training
from review_ng71_pilot import paired
from review_ng75_displacement import require, read, sha
from review_ng77_training import rows


MODELS = ('initial', 'dense', 'bm25', 'Z-96', 'K-96')
SURFACES = ('TRAIN_PILOT', 'TRAIN_SENTINEL')
COMPARISONS = (('K-96', 'Z-96'), ('K-96', 'initial'), ('K-96', 'dense'),
               ('Z-96', 'initial'), ('Z-96', 'dense'))


def advancement(comparisons, doc_ratio, df_ratio, gates):
    kz, ki = comparisons['K-96-minus-Z-96'], comparisons['K-96-minus-initial']
    require(all(np.isfinite(v) and v > 0 for v in (doc_ratio, df_ratio)), 'invalid cost ratios')
    checks = dict(
        ndcg_point=kz['macro']['ndcg10'] >= gates['keep_minus_zero_ndcg_point_min'],
        ndcg_interval=kz['ci95']['ndcg10'][0] > gates['keep_minus_zero_ndcg_95_lower_strictly_above'],
        recall_interval=kz['ci95']['recall100'][0] >= gates['keep_minus_zero_recall_95_lower_min'],
        per_domain_ndcg=all(c['domains'][d]['ndcg10'] >= gates['per_domain_ndcg_floor_vs_zero_and_initial']
                            for c in (kz, ki) for d in metrics.DOMAINS),
        per_domain_recall=all(c['domains'][d]['recall100'] >= gates['per_domain_recall_floor_vs_zero_and_initial']
                              for c in (kz, ki) for d in metrics.DOMAINS),
        document_nnz=doc_ratio <= gates['document_nnz_ratio_vs_initial_max'],
        query_df=df_ratio <= gates['sentinel_query_df_ratio_vs_initial_max'])
    return dict(checks=checks, exploratory_gate_passed=all(checks.values()),
                automatic_scale_authorized=False, independent_holdout=False,
                overall_goal_qualified=False, native_cost_evaluated=False)


def audit_counts(base, run, model, queries, counts):
    root = base / 'NG-0069/evaluation-v2/encode-initial' if model == 'initial' else run / ('encode-' + model)
    query, document = [sparse.load_npz(root / f'{r}.npz') for r in ('query', 'document')]
    if model == 'initial':
        query = query[[q['lexical_index'] for q in queries]]
    require(query.shape[0] == 768 and document.shape[0] == 233009
            and query.shape[1] == document.shape[1], 'cost matrix universe changed')
    for matrix in (query, document):
        require(matrix.has_canonical_format and np.isfinite(matrix.data).all()
                and (matrix.data > 0).all(), 'noncanonical cost payload')
    require(counts['document_nnz'] == len(document.indices)
            and counts['query_nnz'] == len(query.indices)
            and counts['document_csr_bytes'] == sum(x.nbytes for x in
                (document.indices, document.indptr, document.data)), 'NNZ/bytes counts changed')
    df = np.bincount(document.indices, minlength=document.shape[1])
    work = [sum(int(df[j]) for j in query.indices[query.indptr[i]:query.indptr[i + 1]])
            for i in range(len(queries))]
    for surface in SURFACES:
        values = [w for w, q in zip(work, queries, strict=True) if q['surface'] == surface]
        expected = dict(mean=float(np.mean(values)), p95=float(np.quantile(values, .95)))
        require(expected == counts['query_df_by_surface'][surface], 'query-DF work changed')


def trusted_transfer(base, run, rankings, queries):
    """Actual terminal anchor margins, not claims about optimizer causality."""
    witnesses = {r['query_id']: r for r in rows(base / 'NG-0071/pilot-step0-v1/witnesses.jsonl')}
    anchors = read(base / 'NG-0077/preparation-v1/audit/anchors.json')
    lexical = base / 'NG-0069/lexical-v1'
    lq, ld = [sparse.load_npz(lexical / f'lexical-{r}.npz').astype(np.float64)
              for r in ('query', 'document')]
    summaries = {}
    for model in ('Z-96', 'K-96'):
        sq, sd = [sparse.load_npz(run / ('encode-' + model) / f'{r}.npz').astype(np.float64)
                  for r in ('query', 'document')]
        grouped = defaultdict(list)
        for i, q in enumerate(queries):
            if q['surface'] != 'TRAIN_PILOT':
                continue
            record, manifest = witnesses[q['query_id']], anchors[q['query_id']]
            pool, idx = record['pool'], q['lexical_index']
            score = (sq.getrow(i) @ sd[pool].T + lq.getrow(idx) @ ld[pool].T).toarray().ravel()
            other = sd[pool] @ sq.getrow(i).toarray().ravel() + ld[pool] @ lq.getrow(idx).toarray().ravel()
            np.testing.assert_allclose(score, other, rtol=0, atol=1e-12)
            row = rankings[model][i]
            current_ranks = dict(zip(pool, row['reference_staleness']['actual_ranks'], strict=True))
            for a in manifest['anchors']:
                p, n = a['indices']
                margin = float(score[p] - score[n])
                grouped[q['subset']].append(dict(
                    change=margin - a['baseline_margin'], ordered=margin > 0,
                    p_in10=current_ranks[a['positive_id']] <= 10,
                    n_in10=current_ranks[a['rival_id']] <= 10))
        summaries[model] = {d: dict(pairs=len(v), strict_margin_reductions=sum(r['change'] < 0 for r in v),
            mean_margin_change=float(np.mean([r['change'] for r in v])),
            previously_correct_order_lost=sum(not r['ordered'] for r in v),
            rival_in10_positive_out10=sum(r['n_in10'] and not r['p_in10'] for r in v))
            for d, v in grouped.items()}
    return dict(domains=summaries, pool_only=True, shared_parameter_causality_proven=False,
                strict_changes_include_numerical_noise=True)


def review(base, run):
    manifest = read(run / 'inputs.json')
    require(manifest['gates'] == training.GATES, 'pre-training gates changed')
    queries = read(run / 'endpoint-queries.json')
    expected = observation.surface_queries(base, read(run / 'selection.json'), True, include_dev=False)
    require(queries == expected and len(queries) == 768, 'TRAIN-only endpoint selection changed')
    parent = base / 'NG-0077/matched-retention-96-v1'
    training_results = observation.training_closed(parent, training.PHASES)
    last_train = max(read(parent / p / 'exit.json')['finished_unix'] for p in training.PHASES)
    for p in ('audit-training', 'encode-Z-96', 'encode-K-96', *(f'rank-{m}' for m in MODELS)):
        execution.sealed(run / p)
        require(read(run / p / 'started.json')['started_unix'] >= last_train,
                'evaluation overlapped training')
    for m in ('Z-96', 'K-96'):
        result = execution.sealed(run / ('encode-' + m))
        require(result['model_sha256'] == training_results['train-' + m]['model_sha256']
                and result['checkpoint_complete_sha256'] == sha(parent / ('train-' + m) / 'complete.json'),
                'encoding checkpoint identity differs')
    labels = read(base / 'NG-0069/lexical-v1/labels.json')
    rankings, quality, counts = {}, {}, {}
    for model in MODELS:
        root = run / ('rank-' + model)
        result = execution.sealed(root)
        records = rows(root / 'rankings.jsonl')
        require(len(records) == len(queries) and result['queries'] == len(queries)
                and result['all_query_score_and_rank_checks_passed']
                and result['max_independent_score_error'] <= 1e-12
                and not result['locked_test_scored'], 'incomplete independent ranking evidence')
        for row, q in zip(records, queries, strict=True):
            require(row['query_id'] == q['query_id'] and row['domain'] == q['subset']
                    and row['surface'] == q['surface'] and row['split'] == 'TRAIN', 'ranking identity differs')
            metrics.audit_row(row, labels[q['lexical_index']], 233009)
        rankings[model] = records
        quality[model] = {s: metrics.summary([r for r in records if r['surface'] == s]) for s in SURFACES}
        counts[model] = result['counts']
        if model not in ('dense', 'bm25'):
            audit_counts(base, run, model, queries, counts[model])
    comparisons, harms = {}, {}
    for surface in SURFACES:
        selected = {m: [r for r in rankings[m] if r['surface'] == surface] for m in MODELS}
        domains = [r['domain'] for r in selected['initial']]
        comparisons[surface], harms[surface] = {}, {}
        for a, b in COMPARISONS:
            name = a + '-minus-' + b
            differences = [[x[k] - y[k] for k in metrics.METRICS]
                           for x, y in zip(selected[a], selected[b], strict=True)]
            comparisons[surface][name] = paired(differences, domains)
            harms[surface][name] = metrics.harm(selected[b], selected[a])
    ratios = {m: dict(document_nnz=counts[m]['document_nnz'] / counts['initial']['document_nnz'],
        sentinel_query_df=counts[m]['query_df_by_surface']['TRAIN_SENTINEL']['mean']
            / counts['initial']['query_df_by_surface']['TRAIN_SENTINEL']['mean']) for m in ('Z-96', 'K-96')}
    gate = advancement(comparisons['TRAIN_SENTINEL'], ratios['K-96']['document_nnz'],
                       ratios['K-96']['sentinel_query_df'], manifest['gates'])
    outside = {m: {d: dict(queries=sum(r['domain'] == d for r in rankings[m][:384]),
        mean_outside_pool_top10=float(np.mean([len(set(r['top100'][:10]) &
            set(r['reference_staleness']['outside_reference_pool_top100']))
            for r in rankings[m][:384] if r['domain'] == d]))) for d in metrics.DOMAINS}
        for m in ('Z-96', 'K-96')}
    return dict(passed=True, input_sha256=sha(run / 'inputs.json'), quality=quality,
        comparisons=comparisons, harm=harms, counts=counts, cost_ratios=ratios, decision=gate,
        trusted_transfer=trusted_transfer(base, run, rankings, queries), outside_pool=outside,
        quality_gate_is_not_execution_pass=True, independent_holdout=False,
        native_cost_evaluated=False, locked_test_access=False, training_updates=0)
