#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
DEFAULT_POLICIES = (
    'bm25',
    'sae',
    'posting_score',
    'latent_binary_bm25',
    'bm25_plus_latent_binary_bm25_additive_w0p35',
    'bm25_plus_latent_binary_bm25_additive_w0p5',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Explain M310 posting-surface retrieval failures.',
    )
    parser.add_argument('--surface-root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--top-rank-k', type=int, default=10)
    parser.add_argument('--k1', type=float, default=1.2)
    parser.add_argument('--b', type=float, default=0.75)
    parser.add_argument('--query-k3', type=float, default=8.0)
    parser.add_argument(
        '--fusion-bm25-weights',
        default='0.05,0.10,0.20,0.35,0.50',
    )
    parser.add_argument(
        '--focus-policy',
        default='bm25_plus_latent_binary_bm25_additive_w0p35',
    )
    parser.add_argument('--examples-per-cause', type=int, default=5)
    parser.add_argument('--max-rows', type=int, default=0)
    parser.add_argument('--strict', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + '\n',
        encoding='utf-8',
    )


def surface_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files = sorted(root.glob('*/posting_surface.jsonl'))
    if not files and (root / 'posting_surface.jsonl').exists():
        files = [root / 'posting_surface.jsonl']
    if not files:
        raise ValueError(f'no posting_surface.jsonl under {root}')
    return files


def parse_weights(value: str) -> list[float]:
    weights = [float(row.strip()) for row in value.split(',') if row.strip()]
    if not weights:
        raise ValueError('empty fusion weight list')
    return weights


def ranking_metrics(
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
    *,
    ks: Sequence[int] = (10, 20, 100),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    rel_count = max(1, len(relevant))
    for k in ks:
        top = list(ranked_doc_ids[:k])
        hits = [1.0 if doc_id in relevant else 0.0 for doc_id in top]
        metrics[f'recall@{k}'] = sum(hits) / rel_count
        if k in (10, 20):
            rr = 0.0
            for index, hit in enumerate(hits, start=1):
                if hit:
                    rr = 1.0 / index
                    break
            metrics[f'mrr@{k}'] = rr
    top10 = list(ranked_doc_ids[:10])
    dcg = 0.0
    for index, doc_id in enumerate(top10, start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )
    metrics['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0
    precision_sum = 0.0
    hits_so_far = 0.0
    for index, doc_id in enumerate(ranked_doc_ids[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    metrics['map@100'] = precision_sum / rel_count
    return metrics


def average_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: sum(float(row[key]) for row in rows) / len(rows)
        for key in sorted(rows[0])
    }


def evaluate_rankings(
    rankings: Sequence[Sequence[tuple[str, float]]],
    relevant: Sequence[set[str]],
) -> dict[str, float]:
    rows = [
        ranking_metrics([doc_id for doc_id, _score in ranking], rel)
        for ranking, rel in zip(rankings, relevant)
    ]
    return average_metrics(rows)


def rank(
    doc_ids: Sequence[str],
    scores: Sequence[float],
    *,
    top_k: int,
) -> list[tuple[str, float]]:
    return sorted(
        zip(doc_ids, scores),
        key=lambda item: (float(item[1]), item[0]),
        reverse=True,
    )[:top_k]


def minmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    span = high - low
    if span <= 1.0e-12:
        return [0.0 for _value in values]
    return [(float(value) - low) / span for value in values]


def residual_fusion(
    *,
    primary: Sequence[float],
    secondary: Sequence[float],
    weight: float,
) -> list[float]:
    primary_norm = minmax(primary)
    secondary_norm = minmax(secondary)
    return [
        first + weight * max(0.0, second - first)
        for first, second in zip(primary_norm, secondary_norm)
    ]


def additive_fusion(
    *,
    primary: Sequence[float],
    secondary: Sequence[float],
    weight: float,
) -> list[float]:
    primary_norm = minmax(primary)
    secondary_norm = minmax(secondary)
    return [
        first + weight * second
        for first, second in zip(primary_norm, secondary_norm)
    ]


def bm25_tf(
    *,
    tf: float,
    doc_len: float,
    avgdl: float,
    k1: float,
    b: float,
) -> float:
    tf = max(0.0, float(tf))
    if tf <= 0.0:
        return 0.0
    denom = tf + k1 * (1.0 - b + b * doc_len / max(1.0e-9, avgdl))
    return (tf * (k1 + 1.0)) / max(1.0e-9, denom)


def query_tf(*, query_value: float, k3: float) -> float:
    query_value = max(0.0, float(query_value))
    if query_value <= 0.0:
        return 0.0
    return (query_value * (k3 + 1.0)) / max(1.0e-9, query_value + k3)


def to_float(row: dict[str, Any], key: str, *, path: str) -> float:
    value = row.get(key)
    if value is None:
        raise ValueError(f'missing {key}: {path}')
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid {key}: {path}: {value!r}') from exc


def atom_scores(
    candidates: Sequence[dict[str, Any]],
    *,
    k1: float,
    b: float,
    query_k3: float,
    strict: bool,
    row_path: str,
) -> dict[str, list[float]]:
    doc_value_lens: list[float] = []
    impact_lens: list[float] = []
    for candidate in candidates:
        atoms = candidate.get('sae_atoms') or []
        if not isinstance(atoms, list):
            raise ValueError(f'invalid sae_atoms: {row_path}')
        doc_value_lens.append(
            sum(max(0.0, float(atom.get('doc_value') or 0.0))
                for atom in atoms),
        )
        impact_lens.append(
            sum(max(0.0, abs(float(atom.get('impact') or 0.0)))
                for atom in atoms),
        )
    avg_doc_value_len = sum(doc_value_lens) / max(1, len(doc_value_lens))
    avg_impact_len = sum(impact_lens) / max(1, len(impact_lens))

    idf_dot: list[float] = []
    value_bm25: list[float] = []
    impact_bm25: list[float] = []
    binary_bm25: list[float] = []
    for candidate_index, candidate in enumerate(candidates):
        atoms = candidate.get('sae_atoms') or []
        dot_score = 0.0
        value_score = 0.0
        impact_score = 0.0
        binary_score = 0.0
        for atom_index, atom in enumerate(atoms):
            path = f'{row_path}:{candidate_index}:sae_atoms:{atom_index}'
            try:
                idf = to_float(atom, 'idf', path=path)
                query_value = to_float(atom, 'query_value', path=path)
                doc_value = to_float(atom, 'doc_value', path=path)
                impact = to_float(atom, 'impact', path=path)
                idf_impact = to_float(atom, 'idf_impact', path=path)
            except ValueError:
                if strict:
                    raise
                continue
            qtf = query_tf(query_value=query_value, k3=query_k3)
            dot_score += idf_impact
            value_score += idf * qtf * bm25_tf(
                tf=doc_value,
                doc_len=doc_value_lens[candidate_index],
                avgdl=avg_doc_value_len,
                k1=k1,
                b=b,
            )
            impact_score += idf * bm25_tf(
                tf=abs(impact),
                doc_len=impact_lens[candidate_index],
                avgdl=avg_impact_len,
                k1=k1,
                b=b,
            )
            binary_score += idf * qtf
        idf_dot.append(dot_score)
        value_bm25.append(value_score)
        impact_bm25.append(impact_score)
        binary_bm25.append(binary_score)
    return {
        'latent_idf_dot': idf_dot,
        'latent_value_bm25': value_bm25,
        'latent_impact_bm25': impact_bm25,
        'latent_binary_bm25': binary_bm25,
    }


def source_scores_for_row(
    row: dict[str, Any],
    *,
    args: argparse.Namespace,
    row_path: str,
) -> tuple[list[str], dict[str, list[float]]]:
    candidates = row.get('candidates') or []
    doc_ids = [str(candidate['doc_id']) for candidate in candidates]
    bm25_scores = [
        float(candidate.get('bm25_score') or 0.0)
        for candidate in candidates
    ]
    sae_scores = [
        float(candidate.get('sae_score') or 0.0)
        for candidate in candidates
    ]
    posting_scores = [
        float(candidate.get('posting_score') or 0.0)
        for candidate in candidates
    ]
    traversal_scores = [
        float(candidate.get('posting_traversal_score') or 0.0)
        for candidate in candidates
    ]
    emitted_latent_scores = [
        float(candidate.get('latent_score') or 0.0)
        for candidate in candidates
    ]
    emitted_latent_posting_scores = [
        float(candidate.get('latent_posting_score') or 0.0)
        for candidate in candidates
    ]
    scores: dict[str, list[float]] = {
        'bm25': bm25_scores,
        'sae': sae_scores,
        'posting_score': posting_scores,
        'traversal': traversal_scores,
    }
    latent_scores = atom_scores(
        candidates,
        k1=args.k1,
        b=args.b,
        query_k3=args.query_k3,
        strict=args.strict,
        row_path=row_path,
    )
    scores.update(latent_scores)
    if any(score > 0.0 for score in emitted_latent_scores):
        scores['emitted_latent_score'] = emitted_latent_scores
    if any(score > 0.0 for score in emitted_latent_posting_scores):
        scores['emitted_latent_posting_score'] = emitted_latent_posting_scores

    for latent_name, latent in latent_scores.items():
        for weight in parse_weights(args.fusion_bm25_weights):
            suffix = str(weight).replace('.', 'p')
            scores[f'bm25_plus_{latent_name}_residual_w{suffix}'] = (
                residual_fusion(
                    primary=latent,
                    secondary=bm25_scores,
                    weight=weight,
                )
            )
            scores[f'bm25_plus_{latent_name}_additive_w{suffix}'] = (
                additive_fusion(
                    primary=latent,
                    secondary=bm25_scores,
                    weight=weight,
                )
            )
    return doc_ids, scores


def source_hit(
    doc_ids: Sequence[str],
    scores: Sequence[float],
    relevant: set[str],
    *,
    top_k: int,
) -> tuple[bool, int | None]:
    rows = rank(doc_ids, scores, top_k=top_k)
    for index, (doc_id, _score) in enumerate(rows, start=1):
        if doc_id in relevant:
            return True, index
    return False, None


def relevant_candidate_flags(
    candidates: Sequence[dict[str, Any]],
    relevant: set[str],
) -> dict[str, bool]:
    flags = {
        'bm25_evidence': False,
        'sae_evidence': False,
        'latent_source': False,
        'latent_fused_source': False,
        'top_posting_source': False,
        'forced': False,
    }
    for candidate in candidates:
        if str(candidate.get('doc_id')) not in relevant:
            continue
        source = candidate.get('source_flags') or {}
        flags['bm25_evidence'] |= bool(candidate.get('bm25_tokens'))
        flags['sae_evidence'] |= bool(candidate.get('sae_atoms'))
        flags['latent_source'] |= bool(source.get('from_latent'))
        flags['latent_fused_source'] |= bool(source.get('from_latent_fused'))
        flags['top_posting_source'] |= bool(source.get('from_top_posting'))
        flags['forced'] |= bool(source.get('forced_positive'))
    return flags


def top_negative_type(
    candidates: Sequence[dict[str, Any]],
    ranked_doc_ids: Sequence[str],
    relevant: set[str],
    *,
    top_k: int,
) -> str:
    by_id = {str(candidate.get('doc_id')): candidate for candidate in candidates}
    for doc_id in ranked_doc_ids[:top_k]:
        if doc_id in relevant:
            return 'top_has_positive'
        candidate = by_id.get(doc_id)
        if candidate is None:
            continue
        has_bm25 = bool(candidate.get('bm25_tokens'))
        has_sae = bool(candidate.get('sae_atoms'))
        source = candidate.get('source_flags') or {}
        if bool(source.get('from_latent')) and not has_bm25:
            return 'latent_only_false_positive'
        if has_bm25 and has_sae:
            return 'bm25_sae_false_positive'
        if has_bm25:
            return 'bm25_false_positive'
        if has_sae:
            return 'sae_false_positive'
    return 'unknown_false_positive'


def classify_policy(
    *,
    policy: str,
    policy_hit: bool,
    policy_rank: int | None,
    source_hits: dict[str, bool],
    relevant_in_candidates: bool,
    relevant_flags: dict[str, bool],
    candidates: Sequence[dict[str, Any]],
    policy_ranked_doc_ids: Sequence[str],
    relevant: set[str],
    top_rank_k: int,
) -> str:
    if not relevant_in_candidates:
        return 'candidate_miss'
    if policy_hit:
        if policy_rank is not None and policy_rank <= top_rank_k:
            return 'hit_top_rank'
        return 'hit_but_low_rank'
    if relevant_flags.get('forced'):
        return 'forced_positive_not_ranked'
    if source_hits.get('bm25') and not source_hits.get(policy):
        return 'bm25_hit_suppressed'
    if source_hits.get('sae') and not source_hits.get(policy):
        return 'sae_hit_suppressed'
    if source_hits.get('latent_binary_bm25') and not source_hits.get(policy):
        return 'latent_hit_suppressed'
    if relevant_flags.get('bm25_evidence') and relevant_flags.get('sae_evidence'):
        return 'relevant_has_both_evidence_but_ranked_out'
    if relevant_flags.get('bm25_evidence'):
        return 'bm25_evidence_ranked_out'
    if relevant_flags.get('sae_evidence'):
        return 'sae_evidence_ranked_out'
    return top_negative_type(
        candidates,
        policy_ranked_doc_ids,
        relevant,
        top_k=top_rank_k,
    )


def row_query_text(row: dict[str, Any]) -> str:
    terms = row.get('query_terms') or []
    return ' '.join(str(term) for term in terms[:32])


def summarize_surface(
    *,
    args: argparse.Namespace,
    rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    policies = set(DEFAULT_POLICIES)
    policies.add(args.focus_policy)
    policy_rankings: dict[str, list[list[tuple[str, float]]]] = defaultdict(list)
    relevant_rows: list[set[str]] = []
    per_policy_causes: dict[str, Counter[str]] = defaultdict(Counter)
    per_policy_first_ranks: dict[str, list[int]] = defaultdict(list)
    per_dataset_causes: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter),
    )
    examples: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list),
    )
    diagnostics = Counter()
    dataset_rows = Counter()

    for row_index, row in enumerate(rows):
        if args.max_rows > 0 and row_index >= args.max_rows:
            break
        candidates = row.get('candidates') or []
        relevant = set(str(value) for value in row.get('relevant') or [])
        if not candidates or not relevant:
            continue
        dataset = str(row.get('dataset') or 'unknown')
        query_id = str(row.get('query_id') or '')
        row_path = f'{dataset}:{query_id}:{row_index}'
        doc_ids, scores = source_scores_for_row(
            row,
            args=args,
            row_path=row_path,
        )
        source_hits = {}
        source_ranks = {}
        for name, values in scores.items():
            hit, first_rank = source_hit(
                doc_ids,
                values,
                relevant,
                top_k=args.top_k,
            )
            source_hits[name] = hit
            source_ranks[name] = first_rank
        relevant_in_candidates = bool(relevant.intersection(doc_ids))
        relevant_flags = relevant_candidate_flags(candidates, relevant)
        relevant_rows.append(relevant)
        dataset_rows[dataset] += 1
        diagnostics['rows'] += 1
        diagnostics['candidates'] += len(candidates)
        diagnostics['candidate_hit'] += int(relevant_in_candidates)

        for policy, values in scores.items():
            if policy not in policies:
                continue
            ranking = rank(doc_ids, values, top_k=args.top_k)
            policy_rankings[policy].append(ranking)
            ranked_doc_ids = [doc_id for doc_id, _score in ranking]
            hit = source_hits[policy]
            first_rank = source_ranks[policy]
            if first_rank is not None:
                per_policy_first_ranks[policy].append(first_rank)
            cause = classify_policy(
                policy=policy,
                policy_hit=hit,
                policy_rank=first_rank,
                source_hits=source_hits,
                relevant_in_candidates=relevant_in_candidates,
                relevant_flags=relevant_flags,
                candidates=candidates,
                policy_ranked_doc_ids=ranked_doc_ids,
                relevant=relevant,
                top_rank_k=args.top_rank_k,
            )
            per_policy_causes[policy][cause] += 1
            per_dataset_causes[dataset][policy][cause] += 1
            bucket = examples[policy][cause]
            if len(bucket) < args.examples_per_cause:
                bucket.append({
                    'dataset': dataset,
                    'query_id': query_id,
                    'query_terms': row_query_text(row),
                    'positive_count': len(relevant),
                    'candidate_count': len(candidates),
                    'first_rank': first_rank,
                    'bm25_rank': source_ranks.get('bm25'),
                    'sae_rank': source_ranks.get('sae'),
                    'latent_rank': source_ranks.get('latent_binary_bm25'),
                    'relevant_flags': relevant_flags,
                    'top_docs': ranked_doc_ids[:5],
                    'relevant_sample': sorted(relevant)[:5],
                })

    metrics = {
        policy: evaluate_rankings(rankings, relevant_rows)
        for policy, rankings in sorted(policy_rankings.items())
    }
    cause_summary = {
        policy: dict(counter)
        for policy, counter in sorted(per_policy_causes.items())
    }
    first_rank_summary = {
        policy: {
            'count': len(values),
            'mean': sum(values) / len(values) if values else None,
            'top10_rate': (
                sum(1 for value in values if value <= args.top_rank_k)
                / len(values)
                if values else None
            ),
        }
        for policy, values in sorted(per_policy_first_ranks.items())
    }
    return {
        'config': {
            'surface_root': str(args.surface_root),
            'top_k': args.top_k,
            'top_rank_k': args.top_rank_k,
            'focus_policy': args.focus_policy,
            'policies': sorted(policy_rankings),
            'max_rows': args.max_rows,
        },
        'dataset_rows': dict(sorted(dataset_rows.items())),
        'diagnostics': dict(diagnostics),
        'metrics': metrics,
        'cause_summary': cause_summary,
        'first_rank_summary': first_rank_summary,
        'per_dataset_causes': {
            dataset: {
                policy: dict(counter)
                for policy, counter in sorted(policy_map.items())
            }
            for dataset, policy_map in sorted(per_dataset_causes.items())
        },
        'examples': {
            policy: dict(cause_map)
            for policy, cause_map in sorted(examples.items())
        },
    }


def fmt(value: float | None) -> str:
    if value is None:
        return ''
    return f'{value:.4f}'


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    focus = payload['config']['focus_policy']
    lines = [
        '# M310 Surface Taxonomy',
        '',
        f"Surface: `{payload['config']['surface_root']}`",
        f'Focus policy: `{focus}`',
        '',
        '## Metrics',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for policy, row in payload['metrics'].items():
        lines.append(
            '| '
            + ' | '.join([
                f'`{policy}`',
                fmt(row.get('recall@100')),
                fmt(row.get('mrr@20')),
                fmt(row.get('ndcg@10')),
                fmt(row.get('map@100')),
            ])
            + ' |',
        )
    lines.extend([
        '',
        '## Focus Policy Causes',
        '',
        '| Cause | Count |',
        '| --- | ---: |',
    ])
    for cause, count in sorted(
        payload['cause_summary'].get(focus, {}).items(),
        key=lambda item: (-item[1], item[0]),
    ):
        lines.append(f'| `{cause}` | {count} |')
    lines.extend(['', '## Focus Examples', ''])
    for cause, rows in payload['examples'].get(focus, {}).items():
        lines.append(f'### `{cause}`')
        lines.append('')
        for row in rows:
            lines.append(
                '- '
                + ', '.join([
                    f"`{row['dataset']}`",
                    f"`{row['query_id']}`",
                    f"first_rank={row['first_rank']}",
                    f"bm25_rank={row['bm25_rank']}",
                    f"sae_rank={row['sae_rank']}",
                    f"latent_rank={row['latent_rank']}",
                    f"terms={row['query_terms']!r}",
                ]),
            )
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines).rstrip() + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    files = surface_files(args.surface_root)
    rows = (row for path in files for row in read_jsonl(path))
    payload = summarize_surface(args=args, rows=rows)
    payload['config']['files'] = [str(path) for path in files]
    write_json(args.output_json, payload)
    if args.output_md is not None:
        write_markdown(args.output_md, payload)
    print(json.dumps(payload['diagnostics'], indent=2, sort_keys=True))
    focus = args.focus_policy
    print(json.dumps(payload['metrics'].get(focus, {}), indent=2))
    print(json.dumps(payload['cause_summary'].get(focus, {}), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
