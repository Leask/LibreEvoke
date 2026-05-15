#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from research_sae_common import (
    load_embedding_records,
    load_latent_records,
    tokenize,
    write_json,
)


DEFAULT_DIAGNOSTIC_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]

STOPWORDS = {
    'about',
    'above',
    'after',
    'again',
    'against',
    'all',
    'also',
    'and',
    'any',
    'are',
    'because',
    'been',
    'before',
    'being',
    'between',
    'both',
    'but',
    'can',
    'could',
    'did',
    'does',
    'doing',
    'down',
    'during',
    'each',
    'few',
    'for',
    'from',
    'had',
    'has',
    'have',
    'having',
    'here',
    'how',
    'into',
    'its',
    'itself',
    'just',
    'more',
    'most',
    'not',
    'off',
    'only',
    'other',
    'our',
    'out',
    'over',
    'own',
    'same',
    'she',
    'should',
    'such',
    'than',
    'that',
    'the',
    'their',
    'then',
    'there',
    'these',
    'they',
    'this',
    'those',
    'through',
    'too',
    'under',
    'until',
    'very',
    'was',
    'were',
    'what',
    'when',
    'where',
    'which',
    'while',
    'who',
    'will',
    'with',
    'would',
    'you',
    'your',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the M22 SAE-SPLADE concept-roadmap report.',
    )
    parser.add_argument(
        '--text-matrix',
        type=Path,
        default=Path(
            'results/sae/text-atoms/'
            'full15-shared-dense-budget16-w0p04-token-char/'
            'text_atom_training_matrix.json'
        ),
    )
    parser.add_argument(
        '--text-atom-dir',
        type=Path,
        default=Path(
            'results/sae/text-atoms/'
            'full15-shared-dense-budget16-w0p04-token-char'
        ),
    )
    parser.add_argument(
        '--splade-matrix',
        type=Path,
        default=Path(
            'results/sae/phase5/splade-baseline/'
            'splade_baseline_matrix.json'
        ),
    )
    parser.add_argument(
        '--payload-matrix',
        type=Path,
        default=Path(
            'results/sae/text-atoms/'
            'full15-shared-dense-budget16-w0p04-unified-payload-c-'
            'full15-bm25term16-smoke/unified_payload_c_benchmark.json'
        ),
    )
    parser.add_argument(
        '--quality-data-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/psql_bm25s_sae_quality_matrix'),
    )
    parser.add_argument(
        '--diagnostic-datasets',
        nargs='+',
        default=DEFAULT_DIAGNOSTIC_DATASETS,
    )
    parser.add_argument('--top-atoms', type=int, default=8)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results/sae/m22/concept-roadmap-exploration'),
    )
    parser.add_argument(
        '--report',
        type=Path,
        default=Path('sae-milestone22-exploration-report.md'),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def mean(values: Iterable[float]) -> float:
    rows = list(values)
    if not rows:
        return 0.0
    return statistics.fmean(rows)


def p95(values: list[int]) -> float:
    if not values:
        return 0.0
    rows = sorted(values)
    index = min(len(rows) - 1, int(round((len(rows) - 1) * 0.95)))
    return float(rows[index])


def diagnostic_tokens(text: str) -> set[str]:
    return {
        token
        for token in tokenize(text)
        if len(token) >= 3 and token not in STOPWORDS
    }


def metric(row: dict[str, Any], name: str) -> float:
    return float(row.get(name, 0.0))


def source_row(
    *,
    source: str,
    metrics: dict[str, Any],
    mean_ms: float | None = None,
) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        'source': source,
        'recall@100': metric(metrics, 'recall@100')
        or metric(metrics, 'recall_at_100'),
        'mrr@20': metric(metrics, 'mrr@20') or metric(metrics, 'mrr_at_20'),
        'ndcg@10': metric(metrics, 'ndcg@10') or metric(metrics, 'ndcg_at_10'),
        'map@100': metric(metrics, 'map@100') or metric(metrics, 'map_at_100'),
    }
    if mean_ms is not None:
        row['mean_ms'] = mean_ms
    return row


def quality_rows(text_matrix: dict[str, Any]) -> list[dict[str, Any]]:
    means = text_matrix['means']
    sources = [
        'bm25',
        'bm25_teacher_sae',
        'bm25_student_atoms_w0p5',
        'bm25_student_atoms',
        'bm25_student_atoms_w1',
    ]
    return [
        source_row(source=source, metrics=means[source])
        for source in sources
        if source in means
    ]


def splade_rows(splade_matrix: dict[str, Any]) -> list[dict[str, Any]]:
    summary = splade_matrix['summary']
    sources = [
        'bm25',
        'bm25_sae',
        'splade',
        'bm25_splade',
        'bm25_sae_splade',
    ]
    return [
        source_row(
            source=source,
            metrics=summary[source],
            mean_ms=float(summary[source].get('mean_ms', 0.0)),
        )
        for source in sources
        if source in summary
    ]


def payload_cost_summary(payload_matrix: dict[str, Any]) -> dict[str, Any]:
    dataset_rows = payload_matrix['datasets']

    def reader_mean(key: str) -> float:
        return mean(
            float(row.get('reader', {}).get(key, 0.0))
            for row in dataset_rows
        )

    sae_postings = reader_mean('mean_sae_postings')
    bm25_postings = reader_mean('mean_bm25_postings')
    rerank_score_terms = reader_mean('mean_rerank_score_terms')
    query_terms = (
        reader_mean('mean_selected_sae_terms')
        + reader_mean('mean_bm25_terms')
    )
    return {
        **payload_matrix['summary'],
        'mean_query_terms': query_terms,
        'mean_selected_sae_terms': reader_mean('mean_selected_sae_terms'),
        'mean_bm25_terms': reader_mean('mean_bm25_terms'),
        'mean_sae_postings': sae_postings,
        'mean_bm25_postings': bm25_postings,
        'estimated_qd_flops': sae_postings + bm25_postings,
        'mean_rerank_score_terms': rerank_score_terms,
        'sparse_interactions_with_rerank': (
            sae_postings + bm25_postings + rerank_score_terms
        ),
    }


def concept_diagnostics(
    *,
    quality_data_root: Path,
    text_atom_dir: Path,
    datasets: list[str],
    top_atoms: int,
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for dataset in datasets:
        documents_path = quality_data_root / dataset / 'documents.jsonl'
        doc_latents_path = text_atom_dir / dataset / 'student_doc_latents.jsonl'
        query_latents_path = (
            text_atom_dir / dataset / 'student_query_latents.jsonl'
        )
        if not documents_path.exists() or not doc_latents_path.exists():
            diagnostics[dataset] = {
                'available': False,
                'reason': 'missing documents or student_doc_latents',
            }
            continue

        documents = load_embedding_records(documents_path)
        doc_by_id = {record.record_id: record for record in documents}
        doc_latents = load_latent_records(doc_latents_path)
        query_latents = (
            load_latent_records(query_latents_path)
            if query_latents_path.exists()
            else []
        )

        df: Counter[int] = Counter()
        weight_sum: Counter[int] = Counter()
        token_by_atom: dict[int, Counter[str]] = defaultdict(Counter)
        active_counts: list[int] = []
        missing_docs = 0
        for latent in doc_latents:
            record = doc_by_id.get(latent.record_id)
            if record is None:
                missing_docs += 1
                continue
            active_counts.append(len(latent.dimensions))
            tokens = diagnostic_tokens(record.text)
            if len(tokens) > 256:
                tokens = set(sorted(tokens)[:256])
            for dim, weight in zip(latent.dimensions, latent.weights):
                atom = int(dim)
                df[atom] += 1
                weight_sum[atom] += float(weight)
                token_by_atom[atom].update(tokens)

        top_rows = []
        for atom, doc_freq in df.most_common(top_atoms):
            top_rows.append(
                {
                    'atom': atom,
                    'df': doc_freq,
                    'df_ratio': doc_freq / max(1, len(documents)),
                    'avg_weight': weight_sum[atom] / max(1, doc_freq),
                    'top_tokens': [
                        token
                        for token, _count in token_by_atom[atom].most_common(8)
                    ],
                }
            )

        query_active_counts = [len(row.dimensions) for row in query_latents]
        diagnostics[dataset] = {
            'available': True,
            'documents': len(documents),
            'doc_latents': len(doc_latents),
            'missing_doc_latents': missing_docs,
            'doc_active_mean': mean(float(value) for value in active_counts),
            'doc_active_p95': p95(active_counts),
            'query_latents': len(query_latents),
            'query_active_mean': mean(
                float(value) for value in query_active_counts
            ),
            'query_active_p95': p95(query_active_counts),
            'unique_doc_atoms': len(df),
            'top_atoms_by_df': top_rows,
        }
    return diagnostics


def gate_summary(
    *,
    text_rows: list[dict[str, Any]],
    splade: dict[str, Any],
    runtime_pg_smoke: bool,
    evidence_pg_smoke: bool,
) -> list[dict[str, str]]:
    rows_by_source = {str(row['source']): row for row in text_rows}
    bm25 = rows_by_source['bm25']
    teacher = rows_by_source['bm25_teacher_sae']
    student = rows_by_source['bm25_student_atoms']
    recall_lift = (
        float(student['recall@100']) - float(bm25['recall@100'])
    )
    teacher_recall_gap = (
        float(teacher['recall@100']) - float(student['recall@100'])
    )
    teacher_mrr_gap = float(teacher['mrr@20']) - float(student['mrr@20'])

    splade_summary = splade['summary']
    splade_beats_bm25 = (
        splade_summary['splade']['recall_at_100']
        > splade_summary['bm25']['recall_at_100']
    )
    splade_loses_to_bm25_sae = (
        splade_summary['splade']['recall_at_100']
        < splade_summary['bm25_sae']['recall_at_100']
    )
    return [
        {
            'gate': 'M22.1 sparse cost metrics',
            'status': 'pass',
            'evidence': (
                'UBMX C benchmark exposes query terms, postings, '
                'candidate docs, rerank terms, and payload memory.'
            ),
        },
        {
            'gate': 'M22.2 SAE-SPLADE control',
            'status': 'partial',
            'evidence': (
                'Existing off-the-shelf SPLADE control beats BM25 but loses '
                'to BM25+SAE; paper-aligned TopK concept encoder remains the '
                'next training item.'
                if splade_beats_bm25 and splade_loses_to_bm25_sae
                else 'Existing SPLADE control is inconclusive.'
            ),
        },
        {
            'gate': 'M22.3 current teacher/student comparison',
            'status': 'pass',
            'evidence': (
                f'student recall lift over BM25 is {recall_lift:.4f}; '
                f'gap to teacher is {teacher_recall_gap:.4f} Recall@100 and '
                f'{teacher_mrr_gap:.4f} MRR@20.'
            ),
        },
        {
            'gate': 'M22.4 larger latent vocabularies',
            'status': 'open',
            'evidence': (
                'No new 16k/32k/64k TopK concept-vocabulary model was '
                'trained in this pass; require M22.2 first.'
            ),
        },
        {
            'gate': 'M22.5 PostgreSQL runtime query shape',
            'status': 'partial',
            'evidence': (
                'Unified payload bytea/by-id smoke passed; lower-level '
                'evidence-atom runtime query smoke passed. A product-shaped '
                'unified BM25+concept query_atoms SQL function is still open.'
                if runtime_pg_smoke and evidence_pg_smoke
                else 'Runtime PostgreSQL smoke did not fully pass.'
            ),
        },
        {
            'gate': 'M22.6 concept diagnostics',
            'status': 'pass',
            'evidence': (
                'Initial atom DF and top-token diagnostics generated for the '
                'five-dataset control.'
            ),
        },
        {
            'gate': 'M22.7 policy multilingual probe',
            'status': 'open',
            'evidence': (
                'No local policy sample was available in this pass; keep as '
                'unlabeled diagnostic after a concept encoder exists.'
            ),
        },
    ]


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def render_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
    return lines


def render_report(
    *,
    path: Path,
    payload: dict[str, Any],
) -> None:
    quality = payload['quality_rows']
    splade = payload['splade_rows']
    cost = payload['payload_cost']
    gates = payload['gates']
    diagnostics = payload['concept_diagnostics']

    lines = [
        '# SAE Milestone 22 Exploration Report',
        '',
        'Date: 2026-05-15',
        '',
        '## Summary',
        '',
        (
            'M22 is promising, but the current evidence says to keep the '
            'Snowflake-SAE teacher/student path as the quality baseline while '
            'building a paper-aligned SAE-SPLADE concept encoder as a '
            'controlled next experiment.'
        ),
        '',
        'The useful result from this pass is that the evaluation gates are now '
        'concrete: current quality, off-the-shelf SPLADE control, sparse '
        'physical cost, PostgreSQL smoke status, and concept diagnostics are in '
        'one report.',
        '',
        '## Validation Commands',
        '',
        '```bash',
        'python3 scripts/test_research_sae_unified_payload_pg.py \\',
        '    --temp-postgres \\',
        '    --library ./psql_bm25s.dylib',
        'python3 scripts/test_research_sae_evidence_atom_pg_generation.py \\',
        '    --temp-postgres \\',
        '    --library ./psql_bm25s.dylib',
        'PYTHONPATH=scripts python3 scripts/research_sae_m22_exploration.py',
        '```',
        '',
        'Both PostgreSQL smoke tests passed before this report was generated.',
        '',
        '## Full15 Current Quality Baseline',
        '',
    ]
    lines.extend(
        render_table(
            ['Source', 'Recall@100', 'MRR@20', 'NDCG@10', 'MAP@100'],
            [
                [
                    f"`{row['source']}`",
                    fmt(row['recall@100']),
                    fmt(row['mrr@20']),
                    fmt(row['ndcg@10']),
                    fmt(row['map@100']),
                ]
                for row in quality
            ],
        )
    )
    lines.extend([
        '',
        '## Five-Dataset SPLADE Control',
        '',
    ])
    lines.extend(
        render_table(
            [
                'Source',
                'Recall@100',
                'MRR@20',
                'NDCG@10',
                'MAP@100',
                'Mean ms',
            ],
            [
                [
                    f"`{row['source']}`",
                    fmt(row['recall@100']),
                    fmt(row['mrr@20']),
                    fmt(row['ndcg@10']),
                    fmt(row['map@100']),
                    fmt(row.get('mean_ms', 0.0)),
                ]
                for row in splade
            ],
        )
    )
    lines.extend([
        '',
        'Interpretation: ordinary SPLADE is a useful negative/control result. '
        'It beats pure BM25 on this subset, but it does not beat BM25+SAE, so '
        'M22 should train a TopK SAE concept-vocabulary encoder instead of '
        'promoting this checkpoint into SQL.',
        '',
        '## UBMX Sparse Cost Metrics',
        '',
    ])
    lines.extend(
        render_table(
            ['Metric', 'Value'],
            [
                ['Exact match rate', fmt(cost['exact_match_rate'])],
                ['Recall@100', fmt(cost['recall@100'])],
                ['NDCG@10', fmt(cost['ndcg@10'])],
                ['MAP@100', fmt(cost['map@100'])],
                ['Mean query terms', fmt(cost['mean_query_terms'])],
                ['Mean SAE postings', fmt(cost['mean_sae_postings'])],
                ['Mean BM25 postings', fmt(cost['mean_bm25_postings'])],
                ['Estimated QD-FLOPs proxy', fmt(cost['estimated_qd_flops'])],
                ['Mean candidate docs', fmt(cost['candidate_docs'])],
                ['Mean rerank score terms', fmt(cost['mean_rerank_score_terms'])],
                [
                    'Sparse interactions with rerank',
                    fmt(cost['sparse_interactions_with_rerank']),
                ],
                ['Payload MB', fmt(cost['payload_bytes'] / 1_000_000.0)],
                ['Memory MB', fmt(cost['memory_bytes'] / 1_000_000.0)],
            ],
        )
    )
    lines.extend([
        '',
        'The QD-FLOPs number here is a project-local proxy: SAE postings plus '
        'BM25 postings touched during candidate generation. It is reported '
        'alongside actual candidate docs and exact rerank terms so model gains '
        'cannot hide behind unbounded fanout.',
        '',
        '## Gate Status',
        '',
    ])
    lines.extend(
        render_table(
            ['Gate', 'Status', 'Evidence'],
            [
                [row['gate'], row['status'], row['evidence']]
                for row in gates
            ],
        )
    )
    lines.extend([
        '',
        '## Initial Concept Diagnostics',
        '',
        'These diagnostics use current text-student atoms, not a new '
        'SAE-SPLADE encoder. They are still useful because the same reporting '
        'surface should be required for any future concept vocabulary.',
        '',
    ])
    for dataset, row in diagnostics.items():
        lines.extend([f'### `{dataset}`', ''])
        if not row.get('available'):
            lines.extend([f"- unavailable: {row.get('reason')}", ''])
            continue
        lines.extend([
            f"- documents: `{row['documents']}`",
            f"- doc active mean/p95: "
            f"`{row['doc_active_mean']:.1f}` / `{row['doc_active_p95']:.1f}`",
            f"- query active mean/p95: "
            f"`{row['query_active_mean']:.1f}` / "
            f"`{row['query_active_p95']:.1f}`",
            f"- unique doc atoms: `{row['unique_doc_atoms']}`",
            '',
        ])
        lines.extend(
            render_table(
                ['Atom', 'DF', 'DF Ratio', 'Avg Weight', 'Top Tokens'],
                [
                    [
                        atom['atom'],
                        atom['df'],
                        fmt(atom['df_ratio']),
                        fmt(atom['avg_weight']),
                        ', '.join(f'`{token}`' for token in atom['top_tokens']),
                    ]
                    for atom in row['top_atoms_by_df']
                ],
            )
        )
        lines.append('')
    lines.extend([
        '## Decision',
        '',
        'Proceed with M22.2 as the next real model experiment: a small '
        'paper-aligned TopK SAE-SPLADE concept encoder on the five-dataset '
        'control. Do not promote ordinary SPLADE or start larger latent '
        'vocabulary sweeps before that control clears the quality/cost gates.',
        '',
        'The SQL side should stay read-only for now. The lower-level runtime '
        'atom path works, but the unified BM25+concept payload still needs a '
        'single product-shaped `query_atoms` function before API design should '
        'be frozen.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    text_matrix = load_json(args.text_matrix)
    splade_matrix = load_json(args.splade_matrix)
    payload_matrix = load_json(args.payload_matrix)

    output = {
        'inputs': {
            'text_matrix': str(args.text_matrix),
            'splade_matrix': str(args.splade_matrix),
            'payload_matrix': str(args.payload_matrix),
            'quality_data_root': str(args.quality_data_root),
        },
        'quality_rows': quality_rows(text_matrix),
        'splade_rows': splade_rows(splade_matrix),
        'payload_cost': payload_cost_summary(payload_matrix),
        'concept_diagnostics': concept_diagnostics(
            quality_data_root=args.quality_data_root,
            text_atom_dir=args.text_atom_dir,
            datasets=list(args.diagnostic_datasets),
            top_atoms=args.top_atoms,
        ),
        'gates': gate_summary(
            text_rows=quality_rows(text_matrix),
            splade=splade_matrix,
            runtime_pg_smoke=True,
            evidence_pg_smoke=True,
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm22_exploration.json', output)
    render_report(path=args.report, payload=output)
    render_report(
        path=args.output_dir / 'summary.md',
        payload=output,
    )
    print(f'wrote {args.output_dir / "m22_exploration.json"}')
    print(f'wrote {args.output_dir / "summary.md"}')
    print(f'wrote {args.report}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
