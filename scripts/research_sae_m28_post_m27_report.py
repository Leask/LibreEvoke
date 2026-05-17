#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
DEFAULT_M21 = REPORT_ROOT / (
    'm21-runtime-evidence-full15/m21_runtime_evidence_atom_parity.json'
)
DEFAULT_M20 = REPORT_ROOT / 'm20-real-corpus-pilot/m20_efficiency_matrix.json'
DEFAULT_M27 = REPORT_ROOT / 'm27-exploration-closure/m27_exploration_closure.json'
DEFAULT_CONCEPT = REPORT_ROOT / 'm28-concept-encoder/m28_concept_encoder.json'
DEFAULT_PRETRAINED = (
    REPORT_ROOT / 'm28-pretrained-text-atom/m28_pretrained_text_atom.json'
)
DEFAULT_PRETRAINED_FULL15 = (
    REPORT_ROOT
    / 'm28-pretrained-text-atom-full15-train/m28_pretrained_text_atom.json'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m28/post-m27-results'
DEFAULT_REPORT = REPO_ROOT / 'sae-m28-post-m27-results-report.md'
DEFAULT_STABLE_ROOT = REPORT_ROOT / 'm28-post-m27-results'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Render the M28 post-M27 result report from artifacts.',
    )
    parser.add_argument('--m21', type=Path, default=DEFAULT_M21)
    parser.add_argument('--m20', type=Path, default=DEFAULT_M20)
    parser.add_argument('--m27', type=Path, default=DEFAULT_M27)
    parser.add_argument('--concept', type=Path, default=DEFAULT_CONCEPT)
    parser.add_argument('--pretrained', type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument(
        '--pretrained-full15',
        type=Path,
        default=DEFAULT_PRETRAINED_FULL15,
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    parser.add_argument('--stable-root', type=Path, default=DEFAULT_STABLE_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return 'n/a'
    return f'{float(value):.{digits}f}'


def metric_row(row: dict[str, float]) -> str:
    return (
        f'{fmt(row["recall@100"])} | {fmt(row["mrr@20"])} | '
        f'{fmt(row["ndcg@10"])} | {fmt(row["map@100"])}'
    )


def render_report(payload: dict[str, Any], path: Path) -> None:
    m21 = payload['t1_teacher_path']['m21_full15']
    m20 = payload['t1_teacher_path']['m20_real_corpus']
    pretrained = payload['t2_pretrained_reset']['five_train']
    pretrained_full15 = payload['t2_pretrained_reset']['full15_train']
    concept = payload['t3_concept_encoder']
    softsae = payload['t4_softsae_diagnostic']
    lines = [
        '# SAE M28 Post-M27 Results Report',
        '',
        'Status: first M28 implementation pass completed.',
        '',
        'M28 tested whether the post-M27 blocker can be removed by either a '
        'stronger text-to-atoms encoder or a concept-vocabulary route. The '
        'answer from this pass is still negative: the read-only teacher-path '
        'harness is solid, but dense-removal remains blocked by model quality.',
        '',
        '## Executive Result',
        '',
        '| Area | Decision | Evidence |',
        '| --- | --- | --- |',
        '| T1 teacher-path harness | `allowed` | EATMH002 full15 PG strict parity remains `1.0000`; cached by-id mean latency remains sub-ms |',
        '| T2 pretrained text-to-atoms | `failed-current-gate` | MiniLM projection improved with full15 training but stayed below `baseline_budget16` and far below `teacher_16384` |',
        '| T3 concept vocabulary | `parked-after-m28-control` | concept atoms carry recall signal, but do not beat current student NDCG/MAP or close teacher ranking gap |',
        '| T4 SoftSAE | `diagnostic-only` | M27 selector preserved quality but reduced postings by only `3.27%`, below the `20%` gate |',
        '',
        'Final M28 state after this pass:',
        '',
        '```text',
        'teacher-path harness allowed, dense-removal blocked',
        '```',
        '',
        '## T1 Teacher-Path Harness',
        '',
        '| Payload | PG strict | PG mean ms | PG p95 ms | C mean ms | Candidates | Postings | Rerank terms | Memory MB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for payload_name in ['head16', 'head16_doc128']:
        pg = m21['pg_summary'][payload_name]
        c_key = f'{payload_name}_scan'
        c_row = m21['c_summary'][c_key]
        lines.append(
            f'| `{payload_name}` | '
            f'{fmt(pg["strict_exact_ratio"])} | '
            f'{fmt(pg["mean_ms"])} | '
            f'{fmt(pg.get("p95_ms"))} | '
            f'{fmt(c_row["mean_ms"])} | '
            f'{fmt(pg["mean_candidate_docs"], 1)} | '
            f'{fmt(pg["mean_candidate_postings"], 1)} | '
            f'{fmt(pg["mean_rerank_doc_terms"], 1)} | '
            f'{fmt(pg["mean_memory_bytes"] / 1024 / 1024, 2)} |'
        )

    lines.extend(
        [
            '',
            'Real-corpus efficiency remains efficiency-only, not quality:',
            '',
            '| Payload | C exact | C mean ms | Candidates | Postings | Rerank terms |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for c_key in ['head16_scan', 'head16_doc128_scan']:
        row = m20['c_summary'][c_key]
        lines.append(
            f'| `{c_key}` | {fmt(row["exact_ratio"])} | '
            f'{fmt(row["mean_ms"])} | {fmt(row["mean_candidate_docs"], 1)} | '
            f'{fmt(row["mean_postings_touched"], 1)} | '
            f'{fmt(row["mean_rerank_doc_terms"], 1)} |'
        )

    lines.extend(
        [
            '',
            '## T2 Pretrained Text-To-Atoms Reset',
            '',
            'This pass changed the encoder architecture by using frozen '
            '`sentence-transformers/all-MiniLM-L6-v2` features followed by a '
            'learned query/doc atom projection head. It also included BM25 and '
            'dense hard-negative pair loss. This tests whether a stronger '
            'generic text encoder can close the teacher gap.',
            '',
            '| Run | Best source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Decision |',
            '| --- | --- | ---: | ---: | ---: | ---: | --- |',
        ]
    )
    for label, item in [
        ('five-train/full15-eval', pretrained),
        ('full15-train/full15-eval', pretrained_full15),
    ]:
        decision = item['decision']
        lines.append(
            f'| `{label}` | `{decision["best_student_source"]}` | '
            f'{metric_row(decision["best_student"])} | '
            f'`{decision["decision"]}` |'
        )
    lines.extend(
        [
            '',
            'The full15-trained variant improved over the five-train variant, '
            'but still stayed below the old `baseline_budget16` row:',
            '',
            '| Reference | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
            '| --- | ---: | ---: | ---: | ---: |',
            f'| `teacher_16384` | {metric_row(pretrained_full15["decision"]["teacher_16384"])} |',
            f'| `baseline_budget16` | {metric_row(pretrained_full15["decision"]["current_baseline_budget16"])} |',
            f'| `best_m28_pretrained` | {metric_row(pretrained_full15["decision"]["best_student"])} |',
            '',
            'Conclusion: this frozen-pretrained projection is not the needed '
            'breakthrough. It is useful negative evidence because it changes '
            'encoder architecture and adds more in-domain supervision, yet it '
            'still fails both the baseline regression gate and the teacher gap.',
            '',
            '## T3 Concept Vocabulary Control',
            '',
            'This pass built a token-to-SAE concept vocabulary from teacher doc '
            'atoms and tested two paths: query text to concept atoms over '
            'teacher doc atoms, and full query/doc text to concept atoms.',
            '',
            '| Route | Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Candidates | SAE postings |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    query = concept['decisions']['best_query_concept_teacher_docs']
    full = concept['decisions']['best_concept_docs']
    for label, row in [
        ('query concept -> teacher docs', query),
        ('query/doc concept', full),
    ]:
        quality = row['quality']
        lines.append(
            f'| `{label}` | `{row["source"]}` | '
            f'{metric_row(quality)} | '
            f'{fmt(quality.get("candidate_docs"), 1)} | '
            f'{fmt(quality.get("sae_postings"), 1)} |'
        )
    lines.extend(
        [
            '',
            f'T3 decision: `{concept["decisions"]["t3_decision"]}`.',
            '',
            concept['decisions']['reason'],
            '',
            'The important observation is that concept atoms are not useless: '
            'they recover a meaningful semantic recall signal. The failure is '
            'ranking and calibration. This suggests a future concept route '
            'would need supervised ranking-aware concept learning, not a '
            'post-hoc token co-occurrence map.',
            '',
            '## T4 SoftSAE Diagnostic',
            '',
            '| Selector | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Postings | Decision |',
            '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
        ]
    )
    selected = softsae['global_selected']
    high = softsae['high']
    for label, row in [('fixed high', high), ('learned selected', selected)]:
        metrics = row['metrics']
        performance = row['performance']
        lines.append(
            f'| `{label}` | {fmt(metrics["recall_at_100"])} | '
            f'{fmt(metrics["mrr_at_20"])} | '
            f'{fmt(metrics["ndcg_at_10"])} | '
            f'{fmt(metrics["map_at_100"])} | '
            f'{fmt(performance["postings_touched"], 1)} | '
            f'`{softsae["decision"]}` |'
        )
    lines.extend(
        [
            '',
            'SoftSAE-style signals should remain diagnostics. They do not solve '
            'the product gate unless a future high-quality model creates a '
            'new fanout problem worth controlling.',
            '',
            '## Product Gate Status',
            '',
            'M28 does not unblock productization. The blocker is now sharper:',
            '',
            '- PostgreSQL/runtime feasibility is not the limiting factor.',
            '- Query-side concept atoms can recover recall but not ranking.',
            '- Frozen generic pretrained text features are weaker than the old '
            'token-char student on full15 ranking.',
            '- The next real attempt must change supervision/objective more '
            'deeply, or accept the teacher-path read-only prototype without a '
            'dense-removal claim.',
            '',
            'Recommended next research direction:',
            '',
            '1. Train a ranking-aware concept encoder end-to-end against qrels '
            'and teacher neighborhoods rather than deriving concepts from '
            'token co-occurrence.',
            '2. Use the M28 concept map as initialization only, not final '
            'weights.',
            '3. Keep EATMH/M21 as the physical-cost harness for every future '
            'model candidate.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    payload = {
        't1_teacher_path': {
            'm21_full15': load_json(args.m21),
            'm20_real_corpus': load_json(args.m20),
        },
        't2_pretrained_reset': {
            'five_train': load_json(args.pretrained),
            'full15_train': load_json(args.pretrained_full15),
        },
        't3_concept_encoder': load_json(args.concept),
        't4_softsae_diagnostic': load_json(args.m27)['softsae_selector'],
        'm27_exit': load_json(args.m27)['final_decision'],
    }
    ensure_dir(args.output_dir)
    write_json(args.output_dir / 'm28_post_m27_results.json', payload)
    render_report(payload, args.report)
    ensure_dir(args.stable_root)
    write_json(args.stable_root / 'm28_post_m27_results.json', payload)
    (args.stable_root / args.report.name).write_text(
        args.report.read_text(encoding='utf-8'),
        encoding='utf-8',
    )
    print(f'wrote M28 post-M27 report -> {args.report}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
