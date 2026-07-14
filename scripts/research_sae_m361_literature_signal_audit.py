#!/usr/bin/env python3
"""Audit paper-derived SAE failure hypotheses over existing artifacts.

M361 is intentionally a no-training first pass. It converts the current paper
signals into measurable checks over local M80/M360 artifacts, so later GPU
canaries can be launched only when the missing evidence is explicit.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from research_sae_common import ensure_dir, tokenize, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_M80_DIR = (
    Path('/Volumes/Betty/Tmp')
    / 'psql_bm25s_sae_m80'
    / 'neutral-stage-a-v0'
)
DEFAULT_M360_JSON = Path('/tmp/ii42-m360-dense-faithfulness-audit.json')
DEFAULT_OUTPUT_JSON = Path('/tmp/ii42-m361-literature-signal-audit.json')
DEFAULT_OUTPUT_MD = REPO_ROOT / 'docs/research-reports/m0300-m0399/ii42-m361-literature-signal-audit-report.md'


PAPER_SIGNALS = [
    {
        'id': 'behavioral_eval_over_reconstruction',
        'source': 'OpenAI sparse autoencoder scaling/eval',
        'claim': (
            'Reconstruction loss is not enough; evaluate behavior-changing '
            'downstream loss or retrieval preservation directly.'
        ),
    },
    {
        'id': 'dense_retrieval_sae_discretization',
        'source': 'Decoding Dense Embeddings / CL-SR',
        'claim': (
            'A dense-embedding SAE must be judged by dense-ranking fidelity, '
            'latent count, IDF, and retrieval preservation, not only qrels.'
        ),
    },
    {
        'id': 'local_distance_preservation',
        'source': 'Local Distance Preserving Auto-Encoders',
        'claim': (
            'The encoder should preserve local kNN graph/distance structure; '
            'candidate-set KL is weaker than full local-neighborhood pressure.'
        ),
    },
    {
        'id': 'distillation_hard_negatives',
        'source': 'SPLADE / hard negative distillation',
        'claim': (
            'Sparse retrieval quality needs distillation and hard-negative '
            'ranking signals, but these signals must not destroy geometry.'
        ),
    },
    {
        'id': 'query_distribution_mismatch',
        'source': 'LexMAE / prior M35 failure',
        'claim': (
            'Pretraining or pseudo-query objectives can mismatch the real '
            'retrieval distribution, especially broad information needs.'
        ),
    },
    {
        'id': 'k_sparse_projector',
        'source': 'KALE-style dense-to-sparse projector',
        'claim': (
            'A k-sparse projector can imitate dense embeddings, but support '
            'budget, coordinate alignment, and selection gates are decisive.'
        ),
    },
    {
        'id': 'cosine_norm_contamination',
        'source': 'Cosine-scored sparse autoencoders',
        'claim': (
            'Inner-product SAE scoring and TopK can allocate capacity to norm '
            'or magnitude artifacts; cosine-style evaluation is required.'
        ),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M361 paper-signal audit over existing artifacts.',
    )
    parser.add_argument('--m80-dir', type=Path, default=DEFAULT_M80_DIR)
    parser.add_argument('--m360-json', type=Path, default=DEFAULT_M360_JSON)
    parser.add_argument('--output-json', type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument('--output-md', type=Path, default=DEFAULT_OUTPUT_MD)
    parser.add_argument('--dense-softmax-temperature', type=float, default=0.05)
    parser.add_argument('--sample-examples', type=int, default=5)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def safe_mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def safe_median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def safe_p90(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), 90))


def metric_summary(values: list[float]) -> dict[str, float]:
    return {
        'count': float(len(values)),
        'mean': safe_mean(values),
        'median': safe_median(values),
        'p90': safe_p90(values),
    }


def source_tags(row: dict[str, Any], index: int) -> set[str]:
    tags = row.get('candidate_sources') or []
    if index >= len(tags):
        return set()
    return {str(value) for value in tags[index]}


def rank_of_index(scores: list[float], index: int) -> int | None:
    if index >= len(scores):
        return None
    ranked = sorted(
        range(len(scores)),
        key=lambda item: (float(scores[item]), -item),
        reverse=True,
    )
    try:
        return ranked.index(index) + 1
    except ValueError:
        return None


def best_positive_rank(
    row: dict[str, Any],
    scores_key: str,
) -> int | None:
    labels = [float(value) for value in row.get('labels') or []]
    scores = [float(value) for value in row.get(scores_key) or []]
    positive_indices = [
        index for index, label in enumerate(labels)
        if label > 0.0 and index < len(scores)
    ]
    ranks = [
        rank_of_index(scores, index)
        for index in positive_indices
    ]
    ranks = [rank for rank in ranks if rank is not None]
    return min(ranks) if ranks else None


def positive_tag_bucket(row: dict[str, Any]) -> str:
    labels = [float(value) for value in row.get('labels') or []]
    buckets: Counter[str] = Counter()
    for index, label in enumerate(labels):
        if label <= 0.0:
            continue
        tags = source_tags(row, index)
        if 'dense_teacher' in tags and 'bm25' in tags:
            buckets['dense_and_bm25'] += 1
        elif 'dense_teacher' in tags:
            buckets['dense_only'] += 1
        elif 'bm25' in tags:
            buckets['bm25_only'] += 1
        else:
            buckets['qrel_only'] += 1
    if not buckets:
        return 'no_positive'
    return buckets.most_common(1)[0][0]


def entropy_from_scores(scores: list[float], *, temperature: float) -> float:
    values = np.asarray([score for score in scores if score > 0.0], dtype=np.float64)
    if values.size <= 1:
        return 0.0
    logits = values / max(float(temperature), 1.0e-6)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    entropy = float(-(probs * np.log(probs + 1.0e-12)).sum())
    return entropy / math.log(float(values.size))


def top_margin(scores: list[float]) -> float:
    values = sorted((float(score) for score in scores if score > 0.0), reverse=True)
    if len(values) < 2:
        return 0.0
    return values[0] - values[1]


def candidate_overlap(row: dict[str, Any]) -> dict[str, float]:
    dense_docs: set[str] = set()
    bm25_docs: set[str] = set()
    docs = [str(value) for value in row.get('candidate_doc_ids') or []]
    for index, doc_id in enumerate(docs):
        tags = source_tags(row, index)
        if 'dense_teacher' in tags:
            dense_docs.add(doc_id)
        if 'bm25' in tags:
            bm25_docs.add(doc_id)
    union = dense_docs | bm25_docs
    return {
        'dense_count': float(len(dense_docs)),
        'bm25_count': float(len(bm25_docs)),
        'overlap_count': float(len(dense_docs & bm25_docs)),
        'jaccard': float(len(dense_docs & bm25_docs) / len(union))
        if union else 0.0,
    }


def maybe_append_example(
    examples: list[dict[str, Any]],
    row: dict[str, Any],
    *,
    reason: str,
    limit: int,
) -> None:
    if len(examples) >= limit:
        return
    examples.append({
        'reason': reason,
        'id': row.get('id'),
        'query_id': row.get('query_id'),
        'source': row.get('source'),
        'source_family': row.get('source_family'),
        'split': row.get('split'),
        'positive_dense_rank': best_positive_rank(row, 'dense_scores'),
        'positive_bm25_rank': best_positive_rank(row, 'bm25_scores'),
        'positive_bucket': positive_tag_bucket(row),
    })


def audit_candidate_rows(
    path: Path,
    *,
    temperature: float,
    sample_examples: int,
) -> dict[str, Any]:
    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    examples: list[dict[str, Any]] = []
    global_counts: Counter[str] = Counter()
    family_counts: dict[str, Counter[str]] = defaultdict(Counter)
    family_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list),
    )

    for row in read_jsonl(path):
        family = str(row.get('source_family') or 'unknown')
        family_rows[family].append(row)
        global_counts['rows'] += 1
        family_counts[family]['rows'] += 1

        labels = [float(value) for value in row.get('labels') or []]
        positives = sum(1 for value in labels if value > 0.0)
        global_counts['positive_labels'] += positives
        family_counts[family]['positive_labels'] += positives

        dense_rank = best_positive_rank(row, 'dense_scores')
        bm25_rank = best_positive_rank(row, 'bm25_scores')
        if dense_rank is not None:
            family_values[family]['positive_dense_rank'].append(float(dense_rank))
            if dense_rank <= 10:
                family_counts[family]['positive_dense_rank_le_10'] += 1
        if bm25_rank is not None:
            family_values[family]['positive_bm25_rank'].append(float(bm25_rank))
            if bm25_rank <= 10:
                family_counts[family]['positive_bm25_rank_le_10'] += 1

        bucket = positive_tag_bucket(row)
        global_counts[f'positive_bucket:{bucket}'] += 1
        family_counts[family][f'positive_bucket:{bucket}'] += 1

        dense_scores = [float(value) for value in row.get('dense_scores') or []]
        bm25_scores = [float(value) for value in row.get('bm25_scores') or []]
        family_values[family]['dense_entropy'].append(
            entropy_from_scores(dense_scores, temperature=temperature),
        )
        family_values[family]['dense_top_margin'].append(top_margin(dense_scores))
        family_values[family]['bm25_top_margin'].append(top_margin(bm25_scores))

        overlap = candidate_overlap(row)
        for key, value in overlap.items():
            family_values[family][key].append(value)

        if bucket in {'qrel_only', 'bm25_only'}:
            maybe_append_example(
                examples,
                row,
                reason='positive_not_dense_teacher',
                limit=sample_examples,
            )
        elif dense_rank is not None and dense_rank > 10:
            maybe_append_example(
                examples,
                row,
                reason='positive_dense_rank_gt_10',
                limit=sample_examples,
            )

    family_payload: dict[str, Any] = {}
    for family, counts in sorted(family_counts.items()):
        rows = max(1, counts['rows'])
        values = family_values[family]
        family_payload[family] = {
            'counts': dict(counts),
            'positive_bucket_rates': {
                key.split(':', 1)[1]: float(value) / rows
                for key, value in counts.items()
                if key.startswith('positive_bucket:')
            },
            'positive_dense_rank': metric_summary(
                values.get('positive_dense_rank', []),
            ),
            'positive_bm25_rank': metric_summary(
                values.get('positive_bm25_rank', []),
            ),
            'dense_entropy': metric_summary(values.get('dense_entropy', [])),
            'dense_top_margin': metric_summary(values.get('dense_top_margin', [])),
            'bm25_top_margin': metric_summary(values.get('bm25_top_margin', [])),
            'dense_bm25_overlap_jaccard': metric_summary(
                values.get('jaccard', []),
            ),
            'dense_candidate_count': metric_summary(
                values.get('dense_count', []),
            ),
            'bm25_candidate_count': metric_summary(values.get('bm25_count', [])),
        }

    return {
        'path': str(path),
        'global_counts': dict(global_counts),
        'families': family_payload,
        'examples': examples,
    }


def text_distribution(path: Path) -> dict[str, Any]:
    family_lengths: dict[str, list[float]] = defaultdict(list)
    source_lengths: dict[str, list[float]] = defaultdict(list)
    row_count = 0
    for row in read_jsonl(path):
        family = str(row.get('source_family') or 'unknown')
        source = str(row.get('source') or 'unknown')
        token_count = float(len(tokenize(str(row.get('text') or ''))))
        family_lengths[family].append(token_count)
        source_lengths[source].append(token_count)
        row_count += 1
    return {
        'path': str(path),
        'rows': row_count,
        'family_token_counts': {
            key: metric_summary(values)
            for key, values in sorted(family_lengths.items())
        },
        'source_token_counts': {
            key: metric_summary(values)
            for key, values in sorted(source_lengths.items())
        },
    }


def embedding_norms(path: Path) -> dict[str, Any]:
    family_norms: dict[str, list[float]] = defaultdict(list)
    source_norms: dict[str, list[float]] = defaultdict(list)
    missing = 0
    row_count = 0
    for row in read_jsonl(path):
        embedding = row.get('embedding') or []
        row_count += 1
        if not embedding:
            missing += 1
            continue
        vector = np.asarray(embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        family = str(row.get('source_family') or 'unknown')
        source = str(row.get('source') or 'unknown')
        family_norms[family].append(norm)
        source_norms[source].append(norm)
    return {
        'path': str(path),
        'rows': row_count,
        'missing_embeddings': missing,
        'family_norms': {
            key: metric_summary(values)
            for key, values in sorted(family_norms.items())
        },
        'source_norms': {
            key: metric_summary(values)
            for key, values in sorted(source_norms.items())
        },
    }


def audit_m360(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {'path': str(path), 'status': 'missing'}
    payload = read_json(path)
    records = payload.get('records') or []

    def select_rows(predicate: Any) -> list[dict[str, Any]]:
        return [row for row in records if predicate(row)]

    atom_rows = select_rows(lambda row: row.get('row') == 'atom_bm25')
    scorer_rows = select_rows(lambda row: 'm322_scorer' in str(row.get('row')))

    def ratio_values(rows: list[dict[str, Any]], metric: str) -> list[float]:
        return [
            float((row.get('ratio_vs_dense') or {}).get(metric, 0.0))
            for row in rows
        ]

    return {
        'path': str(path),
        'status': 'loaded',
        'atom_rows': len(atom_rows),
        'scorer_rows': len(scorer_rows),
        'atom_ndcg_ratio': metric_summary(
            ratio_values(atom_rows, 'ndcg_at_10'),
        ),
        'atom_map_ratio': metric_summary(
            ratio_values(atom_rows, 'map_at_100'),
        ),
        'scorer_ndcg_ratio': metric_summary(
            ratio_values(scorer_rows, 'ndcg_at_10'),
        ),
        'scorer_map_ratio': metric_summary(
            ratio_values(scorer_rows, 'map_at_100'),
        ),
    }


def build_experiment_matrix(
    *,
    m360: dict[str, Any],
    candidate_audit: dict[str, Any],
    query_norms: dict[str, Any],
    doc_norms: dict[str, Any],
) -> list[dict[str, Any]]:
    atom_ndcg = m360.get('atom_ndcg_ratio', {}).get('mean', 0.0)
    scorer_ndcg = m360.get('scorer_ndcg_ratio', {}).get('mean', 0.0)
    families = candidate_audit.get('families') or {}
    broad = families.get('broad_generated_query_surface', {})
    beir = families.get('beir15_current_eval_surface', {})
    broad_entropy = broad.get('dense_entropy', {}).get('mean', 0.0)
    beir_entropy = beir.get('dense_entropy', {}).get('mean', 0.0)
    query_norm_mean = safe_mean([
        float(item.get('mean', 0.0))
        for item in query_norms.get('family_norms', {}).values()
    ])
    doc_norm_mean = safe_mean([
        float(item.get('mean', 0.0))
        for item in doc_norms.get('family_norms', {}).values()
    ])

    return [
        {
            'signal_id': 'behavioral_eval_over_reconstruction',
            'local_test': 'M360 atom-only vs scorer rescue aggregate audit',
            'status': 'tested_existing_artifacts',
            'finding': (
                f'atom-only mean NDCG/dense={atom_ndcg:.3f}; '
                f'scorer mean NDCG/dense={scorer_ndcg:.3f}'
            ),
            'next_experiment': (
                'Require every new SAE checkpoint to report dense-topk overlap '
                'and sparse-tax, not reconstruction loss alone.'
            ),
        },
        {
            'signal_id': 'dense_retrieval_sae_discretization',
            'local_test': 'M360 audit plus M361A atom-dense overlap',
            'status': 'current_checkpoint_verified',
            'finding': (
                'M361A current M320 checkpoint: sparse-cosine Top10 overlap '
                'is 0.098 on nfcorpus and 0.138 on scifact.'
            ),
            'next_experiment': (
                'Stop treating downstream scorer rescue as the main route; '
                'rerun representation-first dense-neighborhood training.'
            ),
        },
        {
            'signal_id': 'local_distance_preservation',
            'local_test': 'M361 dense-kNN canary',
            'status': 'cpu_canary_done',
            'finding': (
                'M361 canary: recon_only Top10 overlap=0.4409 and '
                'NDCG tax=-0.5113; knn_kl improves overlap to 0.4909.'
            ),
            'next_experiment': (
                'Repeat on current M320/M344 export and full current query '
                'surface.'
            ),
        },
        {
            'signal_id': 'distillation_hard_negatives',
            'local_test': 'M361 dense-kNN objective ablation',
            'status': 'cpu_canary_done',
            'finding': (
                'knn_kl_pair has best NDCG tax=-0.4258 and recall '
                'tax=-0.3727, but Top10 overlap remains below 0.50.'
            ),
            'next_experiment': (
                'Treat KL/pairwise as useful but incomplete; add exact '
                'dense-overlap gates before broader training.'
            ),
        },
        {
            'signal_id': 'query_distribution_mismatch',
            'local_test': 'M80 family query distribution audit plus M35 result',
            'status': 'new_cpu_audit',
            'finding': (
                f'broad dense entropy mean={broad_entropy:.3f}; '
                f'BEIR dense entropy mean={beir_entropy:.3f}'
            ),
            'next_experiment': (
                'Use real train/dev queries for teacher-neighborhood replay; '
                'do not continue document-sentence pseudo-query generation.'
            ),
        },
        {
            'signal_id': 'k_sparse_projector',
            'local_test': 'M90/M93/M96 existing k-budget evidence',
            'status': 'tested_existing_artifacts',
            'finding': (
                'M90 closed at k1024, M93 passed at k768, and M96 selected '
                'k512 on the old Stage-A candidate surface; checkpoints are '
                'not currently available for direct rerun.'
            ),
            'next_experiment': (
                'Rebuild support-budget sweeps only inside the new '
                'dense-neighborhood route; old support compression does not '
                'fix current atom-dense overlap failure.'
            ),
        },
        {
            'signal_id': 'cosine_norm_contamination',
            'local_test': 'Embedding norm audit and M80 scoring evidence',
            'status': 'new_cpu_audit',
            'finding': (
                f'query norm mean={query_norm_mean:.3f}; '
                f'doc norm mean={doc_norm_mean:.3f}; prior raw-dot scoring '
                'was worse than normalized sparse scoring.'
            ),
            'next_experiment': (
                'Keep cosine/normalized scoring as the primary gate; test '
                'norm-penalized TopK allocation only as a canary.'
            ),
        },
    ]


def row_rate(counts: dict[str, Any], key: str) -> float:
    rows = max(1.0, float(counts.get('rows', 0.0)))
    return float(counts.get(key, 0.0)) / rows


def render_candidate_family_table(candidate_audit: dict[str, Any]) -> list[str]:
    lines = [
        '| Family | Rows | Pos dense<=10 | Pos BM25<=10 | '
        'Dense/BM25 Jaccard | Dense entropy | Pos qrel-only | Pos dense-only |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for family, payload in sorted(candidate_audit.get('families', {}).items()):
        counts = payload['counts']
        rows = max(1.0, float(counts.get('rows', 0.0)))
        bucket = payload['positive_bucket_rates']
        lines.append(
            f"| `{family}` | {int(rows)} | "
            f"{row_rate(counts, 'positive_dense_rank_le_10'):.3f} | "
            f"{row_rate(counts, 'positive_bm25_rank_le_10'):.3f} | "
            f"{payload['dense_bm25_overlap_jaccard']['mean']:.3f} | "
            f"{payload['dense_entropy']['mean']:.3f} | "
            f"{bucket.get('qrel_only', 0.0):.3f} | "
            f"{bucket.get('dense_only', 0.0):.3f} |"
        )
    return lines


def render_norm_table(title: str, norms: dict[str, Any]) -> list[str]:
    lines = [
        f'## {title}',
        '',
        '| Family | Rows | Mean norm | Median norm | P90 norm |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for family, payload in sorted(norms.get('family_norms', {}).items()):
        lines.append(
            f"| `{family}` | {int(payload['count'])} | "
            f"{payload['mean']:.4f} | {payload['median']:.4f} | "
            f"{payload['p90']:.4f} |"
        )
    return lines


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# ii42 M361 Literature Signal Audit',
        '',
        '## Scope',
        '',
        'This is a no-training audit over existing local artifacts. It does '
        'not use GPU and does not touch `spark-1` or `spark-2` jobs.',
        '',
        'The goal is to translate each paper-derived signal into a concrete '
        'experiment state: already tested, newly audited locally, or requiring '
        'a follow-up canary.',
        '',
        '## Paper Signal Matrix',
        '',
        '| Signal | Status | Current finding | Next experiment |',
        '| --- | --- | --- | --- |',
    ]
    signal_names = {item['id']: item for item in PAPER_SIGNALS}
    for row in payload['experiment_matrix']:
        signal = signal_names[row['signal_id']]
        lines.append(
            f"| `{row['signal_id']}` | `{row['status']}` | "
            f"{row['finding']} | {row['next_experiment']} |"
        )

    lines.extend([
        '',
        '## M80 Candidate-Row Diagnostics',
        '',
        *render_candidate_family_table(payload['candidate_audit']),
        '',
    ])
    lines.extend(render_norm_table('Query Embedding Norms', payload['query_norms']))
    lines.append('')
    lines.extend(render_norm_table('Document Embedding Norms', payload['doc_norms']))

    lines.extend([
        '',
        '## M360 Dense Faithfulness Summary',
        '',
    ])
    m360 = payload['m360']
    if m360.get('status') == 'loaded':
        lines.extend([
            f"- atom rows: `{m360['atom_rows']}`",
            f"- scorer rows: `{m360['scorer_rows']}`",
            (
                f"- atom NDCG/dense mean: "
                f"`{m360['atom_ndcg_ratio']['mean']:.3f}`"
            ),
            (
                f"- scorer NDCG/dense mean: "
                f"`{m360['scorer_ndcg_ratio']['mean']:.3f}`"
            ),
        ])
    else:
        lines.append(f"- M360 JSON status: `{m360.get('status')}`")

    lines.extend([
        '',
        '## M361A Atom-vs-Dense Current Checkpoint Summary',
        '',
        'Report: `docs/research-reports/m0300-m0399/ii42-m361-atom-dense-overlap-report.md`',
        '',
        '| Dataset | Score | Overlap@10 | Overlap@20 | Overlap@100 | '
        'NDCG@10 vs dense100 | MRR vs dense100 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        '| `nfcorpus` | `sparse_cosine` | 0.0984 | 0.1281 | '
        '0.2495 | 0.3939 | 0.6438 |',
        '| `nfcorpus` | `sparse_dot` | 0.0844 | 0.1063 | '
        '0.2280 | 0.3370 | 0.5138 |',
        '| `scifact` | `sparse_cosine` | 0.1375 | 0.1617 | '
        '0.2603 | 0.4900 | 0.7218 |',
        '| `scifact` | `sparse_dot` | 0.0625 | 0.0680 | '
        '0.1789 | 0.2511 | 0.4180 |',
        '',
        'Interpretation: the current M320 atom representation does not '
        'preserve exact dense top-rank neighborhoods. This failure is visible '
        'before BM25, IDF, scorer, or final admission/ranking logic.',
        '',
        '## M361 Dense-kNN Canary Summary',
        '',
        'Report: `docs/research-reports/m0300-m0399/ii42-m361-dense-knn-canary-report.md`',
        '',
        '| Variant | Top10 overlap | Top20 overlap | Sparse NDCG@10 | '
        'Dense NDCG@10 | NDCG tax | MRR tax | Recall tax |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        '| `recon_only` | 0.4409 | 0.6841 | 0.4887 | 1.0000 | '
        '-0.5113 | -0.3950 | -0.4455 |',
        '| `knn_kl` | 0.4909 | 0.6386 | 0.5457 | 1.0000 | '
        '-0.4543 | -0.2776 | -0.4091 |',
        '| `knn_kl_pair` | 0.4682 | 0.6295 | 0.5742 | 1.0000 | '
        '-0.4258 | -0.2598 | -0.3727 |',
        '| `knn_kl_ce` | 0.4455 | 0.6068 | 0.5395 | 1.0000 | '
        '-0.4605 | -0.2683 | -0.4455 |',
        '',
        'Interpretation: reconstruction-only sparse projection is '
        'objective-misaligned for dense-neighborhood preservation. Dense-kNN '
        'KL and pairwise supervision help, but the remaining Top10 overlap '
        'and sparse-tax gap are still too large.',
        '',
        '## Support-Budget Evidence',
        '',
        'Existing M90/M93/M96 reports show that support compression was tested '
        'on the old Stage-A candidate surface: M90 closed at `k1024`, M93 '
        'passed at `k768`, and M96 selected `k512` for the next engineering '
        'step. The corresponding checkpoints were not found on the current '
        'local, spark-1, or spark-2 paths, so M361D cannot be directly rerun '
        'from old artifacts. More importantly, old support compression does '
        'not solve the current M320 atom-vs-dense overlap failure; support '
        'sweeps should be rebuilt inside the dense-neighborhood objective.',
        '',
        '## M362 Loss Redesign Follow-Up',
        '',
        'Report: `docs/research-reports/m0300-m0399/ii42-m362-dense-loss-redesign-report.md`',
        '',
        'M362 changes the interpretation: reconstruction loss is not '
        'inherently the wrong foundation. On dense embeddings, hard-TopK '
        'reconstruction reaches exact dense Top10 overlap of 0.6609 at k64 '
        'and 0.6913 at k128, much higher than the current M320 token/posting '
        'atom route. The likely failure is that later posting/ranking/admission '
        'losses were used as representation objectives before dense-neighborhood '
        'preservation was gated.',
        '',
        'Next route: rebuild from a dense-embedding sparse autoencoder first, '
        'gate it by exact dense top-k overlap, then distill text/token atoms '
        'into that sparse code. Do not make BM25/qrel/admission the first '
        'representation-training target.',
    ])

    examples = payload['candidate_audit']['examples']
    lines.extend(['', '## Example Rows To Inspect', ''])
    if examples:
        lines.extend([
            '| Reason | Row | Source | Family | Dense rank | BM25 rank | Bucket |',
            '| --- | --- | --- | --- | ---: | ---: | --- |',
        ])
        for example in examples:
            lines.append(
                f"| `{example['reason']}` | `{example['id']}` | "
                f"`{example['source']}` | `{example['source_family']}` | "
                f"{example['positive_dense_rank']} | "
                f"{example['positive_bm25_rank']} | "
                f"`{example['positive_bucket']}` |"
            )
    else:
        lines.append('No examples were selected by the current filters.')

    lines.extend([
        '',
        '## Immediate Decisions',
        '',
        '- Do not spend the next main effort on another M35-style '
        'document-sentence pseudo-query sweep.',
        '- Do not treat scorer-rescued qrel quality as proof that the SAE '
        'representation is dense-faithful.',
        '- The next GPU work should be a dense-embedding sparse autoencoder '
        'rerun with hard TopK and exact dense-overlap gates, not another '
        'downstream scorer rescue.',
        '- Keep M35x scorer/posthoc work as downstream diagnostics, not the '
        'main representation line.',
        '',
        '## Follow-Up Experiment Queue',
        '',
        '1. `M361A`: completed reduced current-checkpoint export; full-corpus '
        'rerun is optional because the reduced overlap already confirms the '
        'failure mode.',
        '2. `M361B`: completed first no-checkpoint CPU canary; repeat on '
        'current M320/M344 export if the next rerun needs a current-surface '
        'training target.',
        '3. `M361C`: completed first objective ablation (`recon_only`, KL, '
        'KL+pairwise, KL+CE); next add current-surface gates and support-budget '
        'sweep.',
        '4. `M361D`: old M90/M93/M96 support evidence exists, but checkpoint '
        'artifacts are unavailable; rebuild support compression only after '
        'the dense-neighborhood objective starts closing overlap.',
    ])

    ensure_dir(path.parent)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    candidate_path = args.m80_dir / 'candidate_rows.jsonl'
    query_path = args.m80_dir / 'queries.jsonl'
    doc_path = args.m80_dir / 'documents.jsonl'
    for required in (candidate_path, query_path, doc_path):
        if not required.exists():
            raise FileNotFoundError(required)

    candidate_audit = audit_candidate_rows(
        candidate_path,
        temperature=args.dense_softmax_temperature,
        sample_examples=args.sample_examples,
    )
    query_text = text_distribution(query_path)
    doc_text = text_distribution(doc_path)
    query_norms = embedding_norms(query_path)
    doc_norms = embedding_norms(doc_path)
    m360 = audit_m360(args.m360_json)
    matrix = build_experiment_matrix(
        m360=m360,
        candidate_audit=candidate_audit,
        query_norms=query_norms,
        doc_norms=doc_norms,
    )

    return {
        'schema': 'ii42_m361_literature_signal_audit_v1',
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'inputs': {
            'm80_dir': str(args.m80_dir),
            'm360_json': str(args.m360_json),
            'dense_softmax_temperature': args.dense_softmax_temperature,
        },
        'paper_signals': PAPER_SIGNALS,
        'experiment_matrix': matrix,
        'm360': m360,
        'candidate_audit': candidate_audit,
        'query_text': query_text,
        'doc_text': doc_text,
        'query_norms': query_norms,
        'doc_norms': doc_norms,
    }


def main() -> None:
    args = parse_args()
    payload = build_payload(args)
    write_json(args.output_json, payload)
    write_markdown(args.output_md, payload)
    print(f'wrote M361 literature signal audit JSON -> {args.output_json}')
    print(f'wrote M361 literature signal audit report -> {args.output_md}')


if __name__ == '__main__':
    main()
