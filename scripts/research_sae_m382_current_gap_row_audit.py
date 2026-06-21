#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from research_sae_m109_diffsae_aligned_train import (
    first_positive,
    load_candidate_bank,
)
from research_sae_m110_full_corpus_index_eval import load_retriever
from research_sae_m130_bm25sae_stage_b_train import (
    final_bm25_sae_scores,
    load_latent_idf,
    scale_init,
    semantic_scores,
)
from research_sae_m351_candidate_root_checkpoint_eval import (
    fusion_config_from_payload,
    scorer_args_from_payload,
)


RUNS_ROOT = Path('/home/huoju/leask/runs')
DEFAULT_CANDIDATE_ROOT = (
    RUNS_ROOT / 'ii42-rlt-sae-q1-m377-current-gap-q96-firstpos-v1-candidate-rows'
)
DEFAULT_CASES = (
    RUNS_ROOT
    / 'ii42-rlt-sae-q1-m376-q96-vs-m367-current-gap-audit-v1'
    / 'm346_fiqa_q96_gap_cases.jsonl'
)
DEFAULT_OUTPUT_ROOT = (
    RUNS_ROOT / 'ii42-rlt-sae-q1-m382-current-gap-row-failure-audit-v1'
)
DEFAULT_CHECKPOINTS = [
    (
        'q96_teacher',
        RUNS_ROOT
        / 'ii42-rlt-sae-q1-m332-a13-latest-q96d192-b2000-clean-ce-v1'
        / 'bm25sae_stageb_best.pt',
    ),
    (
        'm367_noharm_step500',
        RUNS_ROOT
        / 'ii42-rlt-sae-q1-m367-m362-m360-noharm-replay-b500-probe-v1'
        / 'bm25sae_stageb_step500.pt',
    ),
    (
        'm380_currentgap_best',
        RUNS_ROOT
        / 'ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1'
        / 'bm25sae_stageb_best.pt',
    ),
    (
        'm380_currentgap_step500',
        RUNS_ROOT
        / 'ii42-rlt-sae-q1-m380-m367step500-m378-currentgap-noharm-b500-probe-v1'
        / 'bm25sae_stageb_step500.pt',
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Row-level audit for M380 current-gap replay failures.',
    )
    parser.add_argument('--candidate-root', type=Path, default=DEFAULT_CANDIDATE_ROOT)
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def case_rank_payload(case: dict[str, Any] | None) -> dict[str, Any]:
    if not case:
        return {
            'm369_original_best_positive_rank': None,
            'm374_original_best_positive_rank': None,
            'q96_original_best_positive_rank': None,
        }
    return {
        'm369_original_best_positive_rank': case.get('q32_best_positive_rank'),
        'm374_original_best_positive_rank': case.get('m341_best_positive_rank'),
        'q96_original_best_positive_rank': case.get('q96_best_positive_rank'),
    }


def positive_indices(labels: list[float], limit: int | None = None) -> list[int]:
    upper = len(labels) if limit is None else min(len(labels), int(limit))
    return [index for index, value in enumerate(labels[:upper]) if float(value) > 0.0]


def rank_one_row(
    *,
    scores: torch.Tensor,
    labels: torch.Tensor,
    candidate_doc_ids: list[str],
    top_false_positive_k: int = 5,
) -> dict[str, Any]:
    score_values = scores.float().detach().cpu()
    label_values = labels.float().detach().cpu()
    order = torch.argsort(score_values, descending=True)
    positive_mask = label_values > 0.0
    positive_positions: list[dict[str, Any]] = []
    best_positive_rank: int | None = None
    best_positive_score: float | None = None
    for rank0, candidate_index_tensor in enumerate(order.tolist()):
        candidate_index = int(candidate_index_tensor)
        if bool(positive_mask[candidate_index]):
            rank = rank0 + 1
            score = float(score_values[candidate_index])
            positive_positions.append(
                {
                    'candidate_index': candidate_index,
                    'doc_id': candidate_doc_ids[candidate_index],
                    'rank': rank,
                    'score': score,
                },
            )
            if best_positive_rank is None:
                best_positive_rank = rank
                best_positive_score = score
    top_false_positives: list[dict[str, Any]] = []
    for rank0, candidate_index_tensor in enumerate(order.tolist()):
        candidate_index = int(candidate_index_tensor)
        if bool(positive_mask[candidate_index]):
            continue
        top_false_positives.append(
            {
                'candidate_index': candidate_index,
                'doc_id': candidate_doc_ids[candidate_index],
                'rank': rank0 + 1,
                'score': float(score_values[candidate_index]),
            },
        )
        if len(top_false_positives) >= top_false_positive_k:
            break
    hit20 = best_positive_rank is not None and best_positive_rank <= 20
    return {
        'hit20': bool(hit20),
        'mrr20_contribution': (1.0 / best_positive_rank) if hit20 else 0.0,
        'positive_best_rank': best_positive_rank,
        'positive_best_score': best_positive_score,
        'positive_positions': positive_positions,
        'top_false_positives': top_false_positives,
    }


def load_checkpoint_scorer(
    checkpoint: Path,
    *,
    device: torch.device,
) -> tuple[Any, SimpleNamespace, dict[str, Any], torch.Tensor | None, torch.Tensor, torch.Tensor]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    retriever = load_retriever(checkpoint, device=device)
    retriever.eval()
    scorer_args = scorer_args_from_payload(payload)
    fusion = fusion_config_from_payload(payload)
    latent_idf = load_latent_idf(
        scorer_args.latent_bm25_idf_path,
        n_features=int((payload.get('config') or {}).get('n_features', 16384)),
        device=device,
    )
    sae_scale = scale_init(fusion['sae_scale']).to(device)
    bm25_scale = scale_init(fusion['bm25_scale']).to(device)
    return retriever, scorer_args, fusion, latent_idf, sae_scale, bm25_scale


def score_rows_for_checkpoint(
    *,
    checkpoint: Path,
    bank: Any,
    bank_indices: list[int],
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    retriever, scorer_args, fusion, latent_idf, sae_scale, bm25_scale = load_checkpoint_scorer(
        checkpoint,
        device=device,
    )
    sae_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(bank_indices), batch_size):
            batch = torch.tensor(
                bank_indices[start: start + batch_size],
                dtype=torch.long,
            )
            out = retriever(
                query_emb=bank.query_embeddings[batch].to(device),
                doc_embs=bank.doc_embeddings[batch].to(device),
                feature_mode='hard',
                retrieval_mode='hard',
            )
            bm25 = bank.bm25_scores[batch].to(device)
            sae = semantic_scores(out, args=scorer_args, latent_idf=latent_idf)
            final = final_bm25_sae_scores(
                sae,
                bm25,
                sae_scale=sae_scale,
                bm25_scale=bm25_scale,
                normalize_sae=bool(fusion['normalize_sae']),
                bm25_mode=str(fusion['bm25_mode']),
            )
            sae_chunks.append(sae.detach().cpu())
            final_chunks.append(final.detach().cpu())
    return torch.cat(final_chunks, dim=0), torch.cat(sae_chunks, dim=0)


def classify_delta(delta: float, *, eps: float = 1.0e-12) -> str:
    if delta > eps:
        return 'improved'
    if delta < -eps:
        return 'worsened'
    return 'tied'


def render_markdown(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        '# M382 Current-Gap Row Failure Audit',
        '',
        '## Summary',
        '',
        f"- total fiqa gap rows: {summary['total_fiqa_gap_rows']}",
        f"- kept rows: {summary['kept_rows']}",
        f"- short rows: {summary['short_rows']}",
        f"- m380 best vs m367 step500: {summary['m380_best_vs_m367_step500_counts']}",
        f"- m380 step500 vs m367 step500: {summary['m380_step500_vs_m367_step500_counts']}",
        '',
        '## Short Rows',
        '',
    ]
    if summary['short_row_details']:
        lines.append('| query_id | candidate_count | q96_rank | m369_rank | m374_rank | query |')
        lines.append('|---|---:|---:|---:|---:|---|')
        for row in summary['short_row_details']:
            lines.append(
                '| {query_id} | {candidate_count} | {q96} | {m369} | {m374} | {query} |'.format(
                    query_id=row['query_id'],
                    candidate_count=row['candidate_count'],
                    q96=row.get('q96_original_best_positive_rank'),
                    m369=row.get('m369_original_best_positive_rank'),
                    m374=row.get('m374_original_best_positive_rank'),
                    query=str(row.get('query_text') or '').replace('|', '\\|'),
                ),
            )
    else:
        lines.append('No short rows.')
    lines.extend(['', '## Top Worsen Rows', ''])
    lines.append('| query_id | delta_mrr20 | m367_rank | m380_best_rank | query |')
    lines.append('|---|---:|---:|---:|---|')
    for row in summary['top_worsen_rows']:
        lines.append(
            '| {query_id} | {delta:.6f} | {base} | {target} | {query} |'.format(
                query_id=row['query_id'],
                delta=float(row['m380_best_vs_m367_step500_bm25_sae_mrr20_delta']),
                base=row['checkpoints']['m367_noharm_step500']['bm25_sae_positive_best_rank'],
                target=row['checkpoints']['m380_currentgap_best']['bm25_sae_positive_best_rank'],
                query=str(row.get('query_text') or '').replace('|', '\\|'),
            ),
        )
    lines.extend(['', '## Top Improve Rows', ''])
    lines.append('| query_id | delta_mrr20 | m367_rank | m380_best_rank | query |')
    lines.append('|---|---:|---:|---:|---|')
    for row in summary['top_improve_rows']:
        lines.append(
            '| {query_id} | {delta:.6f} | {base} | {target} | {query} |'.format(
                query_id=row['query_id'],
                delta=float(row['m380_best_vs_m367_step500_bm25_sae_mrr20_delta']),
                base=row['checkpoints']['m367_noharm_step500']['bm25_sae_positive_best_rank'],
                target=row['checkpoints']['m380_currentgap_best']['bm25_sae_positive_best_rank'],
                query=str(row.get('query_text') or '').replace('|', '\\|'),
            ),
        )
    lines.extend(['', '## Row Count Note', ''])
    lines.append(
        'The audit keeps short candidate rows in the raw JSONL, but checkpoint '
        'scoring is only run for rows with at least candidate_k candidates, '
        'matching the M351 evaluation behavior.',
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(
            f'output exists: {args.output_root}; pass --overwrite to replace',
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    raw_rows_all = read_jsonl(args.candidate_root / 'candidate_rows.jsonl')
    query_text_by_id = {
        str(row['id']): str(row.get('text') or '')
        for row in read_jsonl(args.candidate_root / 'queries.jsonl')
    }
    cases_by_query_id = {
        str(row['query_id']): row
        for row in read_jsonl(args.cases)
    }
    gap_raw_rows = [
        row for row in raw_rows_all
        if str(row.get('row_category') or '') == 'fiqa_q96_gap'
    ]
    raw_by_query_id = {str(row['query_id']): row for row in gap_raw_rows}

    short_details: list[dict[str, Any]] = []
    for row in gap_raw_rows:
        query_id = str(row['query_id'])
        candidate_count = len(row.get('candidate_doc_ids') or [])
        if candidate_count >= int(args.candidate_k):
            continue
        case = cases_by_query_id.get(query_id)
        short_details.append(
            {
                'candidate_count': candidate_count,
                'first_positive_position_in_candidate_order': (
                    None if first_positive(row.get('labels') or []) is None
                    else int(first_positive(row.get('labels') or [])) + 1
                ),
                'positive_count': len(positive_indices(row.get('labels') or [])),
                'query_id': query_id,
                'query_text': query_text_by_id.get(query_id)
                or (case or {}).get('query_text'),
                **case_rank_payload(case),
            },
        )

    bank = load_candidate_bank(
        args.candidate_root,
        name=args.candidate_root.name,
        candidate_k=int(args.candidate_k),
        max_rows=0,
        seed=382,
    )
    bank_indices = [
        index for index, category in enumerate(bank.row_categories)
        if category == 'fiqa_q96_gap'
    ]

    row_outputs: dict[str, dict[str, Any]] = {}
    for bank_index in bank_indices:
        query_id = bank.query_ids[bank_index]
        raw = raw_by_query_id[query_id]
        labels = [float(value) for value in raw.get('labels') or []]
        first_pos = first_positive(labels)
        case = cases_by_query_id.get(query_id)
        row_outputs[query_id] = {
            'candidate_count': len(raw.get('candidate_doc_ids') or []),
            'checkpoints': {},
            'first_positive_position_in_candidate_order': (
                None if first_pos is None else int(first_pos) + 1
            ),
            'positive_count': len(positive_indices(labels, int(args.candidate_k))),
            'query_id': query_id,
            'query_text': query_text_by_id.get(query_id) or (case or {}).get('query_text'),
            'was_short_candidate_under_160': False,
            **case_rank_payload(case),
        }

    checkpoint_paths = {label: path for label, path in DEFAULT_CHECKPOINTS}
    for label, checkpoint in DEFAULT_CHECKPOINTS:
        final_scores, sae_scores = score_rows_for_checkpoint(
            checkpoint=checkpoint,
            bank=bank,
            bank_indices=bank_indices,
            batch_size=int(args.batch_size),
            device=device,
        )
        for offset, bank_index in enumerate(bank_indices):
            query_id = bank.query_ids[bank_index]
            raw = raw_by_query_id[query_id]
            candidate_doc_ids = [str(doc_id) for doc_id in raw['candidate_doc_ids'][: int(args.candidate_k)]]
            labels = bank.labels[bank_index]
            final_payload = rank_one_row(
                scores=final_scores[offset],
                labels=labels,
                candidate_doc_ids=candidate_doc_ids,
            )
            sae_payload = rank_one_row(
                scores=sae_scores[offset],
                labels=labels,
                candidate_doc_ids=candidate_doc_ids,
            )
            row_outputs[query_id]['checkpoints'][label] = {
                'bm25_sae_hit20': final_payload['hit20'],
                'bm25_sae_mrr20_contribution': final_payload['mrr20_contribution'],
                'bm25_sae_positive_best_rank': final_payload['positive_best_rank'],
                'bm25_sae_positive_best_score': final_payload['positive_best_score'],
                'bm25_sae_positive_positions': final_payload['positive_positions'],
                'bm25_sae_top_false_positives': final_payload['top_false_positives'],
                'checkpoint': str(checkpoint_paths[label]),
                'sae_hit20': sae_payload['hit20'],
                'sae_mrr20_contribution': sae_payload['mrr20_contribution'],
                'sae_positive_best_rank': sae_payload['positive_best_rank'],
                'sae_positive_best_score': sae_payload['positive_best_score'],
                'sae_positive_positions': sae_payload['positive_positions'],
                'sae_top_false_positives': sae_payload['top_false_positives'],
            }

    audited_rows: list[dict[str, Any]] = []
    for query_id in sorted(row_outputs):
        row = row_outputs[query_id]
        base = row['checkpoints']['m367_noharm_step500']
        best = row['checkpoints']['m380_currentgap_best']
        step500 = row['checkpoints']['m380_currentgap_step500']
        row['m380_best_vs_m367_step500_bm25_sae_rank_delta'] = (
            None
            if base['bm25_sae_positive_best_rank'] is None
            or best['bm25_sae_positive_best_rank'] is None
            else int(best['bm25_sae_positive_best_rank'])
            - int(base['bm25_sae_positive_best_rank'])
        )
        row['m380_best_vs_m367_step500_bm25_sae_mrr20_delta'] = (
            float(best['bm25_sae_mrr20_contribution'])
            - float(base['bm25_sae_mrr20_contribution'])
        )
        row['m380_step500_vs_m367_step500_bm25_sae_rank_delta'] = (
            None
            if base['bm25_sae_positive_best_rank'] is None
            or step500['bm25_sae_positive_best_rank'] is None
            else int(step500['bm25_sae_positive_best_rank'])
            - int(base['bm25_sae_positive_best_rank'])
        )
        row['m380_step500_vs_m367_step500_bm25_sae_mrr20_delta'] = (
            float(step500['bm25_sae_mrr20_contribution'])
            - float(base['bm25_sae_mrr20_contribution'])
        )
        audited_rows.append(row)

    def count_outcomes(delta_key: str) -> dict[str, int]:
        counts = {'improved': 0, 'tied': 0, 'worsened': 0}
        for row in audited_rows:
            counts[classify_delta(float(row[delta_key]))] += 1
        return counts

    top_worsen = sorted(
        audited_rows,
        key=lambda row: float(row['m380_best_vs_m367_step500_bm25_sae_mrr20_delta']),
    )[:5]
    top_improve = sorted(
        audited_rows,
        key=lambda row: float(row['m380_best_vs_m367_step500_bm25_sae_mrr20_delta']),
        reverse=True,
    )[:5]
    summary = {
        'candidate_k': int(args.candidate_k),
        'candidate_root': str(args.candidate_root),
        'cases': str(args.cases),
        'checkpoints': {label: str(path) for label, path in DEFAULT_CHECKPOINTS},
        'kept_rows': len(audited_rows),
        'm380_best_vs_m367_step500_counts': count_outcomes(
            'm380_best_vs_m367_step500_bm25_sae_mrr20_delta',
        ),
        'm380_step500_vs_m367_step500_counts': count_outcomes(
            'm380_step500_vs_m367_step500_bm25_sae_mrr20_delta',
        ),
        'output_root': str(args.output_root),
        'short_row_details': short_details,
        'short_rows': len(short_details),
        'top_improve_rows': top_improve,
        'top_worsen_rows': top_worsen,
        'total_fiqa_gap_rows': len(gap_raw_rows),
    }

    summary_path = args.output_root / 'm382_current_gap_row_audit_summary.json'
    rows_path = args.output_root / 'm382_current_gap_row_audit_rows.jsonl'
    md_path = args.output_root / 'm382_current_gap_row_audit.md'
    write_json(summary_path, summary)
    write_jsonl(rows_path, audited_rows)
    md_path.write_text(render_markdown(summary, audited_rows), encoding='utf-8')
    print(
        json.dumps(
            {
                'kept_rows': len(audited_rows),
                'output_root': str(args.output_root),
                'short_rows': len(short_details),
                'total_fiqa_gap_rows': len(gap_raw_rows),
            },
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
