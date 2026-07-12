#!/usr/bin/env python3
"""Materialize and audit a listwise cross-encoder teacher for M1701."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from train_m1690_paired_sparse_kd import (
    load_model,
    pooled_impacts,
    source_signature,
)


SCHEMA = 'm1701_cross_teacher_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--student-model', type=Path, required=True)
    parser.add_argument('--teacher-model', type=Path, required=True)
    parser.add_argument('--teacher-revision', required=True)
    parser.add_argument(
        '--teacher-kind',
        choices=('sequence_classifier', 'rankt5'),
        default='sequence_classifier',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=2048)
    parser.add_argument('--negatives', type=int, default=15)
    parser.add_argument('--teacher-batch-size', type=int, default=256)
    parser.add_argument('--root-row-batch-size', type=int, default=8)
    parser.add_argument('--query-max-length', type=int, default=64)
    parser.add_argument('--document-max-length', type=int, default=192)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def load_rows(
    path: Path,
    *,
    count: int,
    negatives: int,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as parquet

    columns = (
        'query_id',
        'query',
        'positive_doc_id',
        'positive_text',
        'negative_doc_ids',
        'negative_texts',
        'subset',
    )
    table = parquet.read_table(path, columns=list(columns)).slice(0, count)
    rows = table.to_pylist()
    if len(rows) != count:
        raise ValueError(f'expected {count} rows, found {len(rows)}')
    query_ids = set()
    for row in rows:
        if not str(row['query']).strip() or not str(
            row['positive_text']
        ).strip():
            raise ValueError('empty query or positive text')
        if len(row['negative_texts']) != negatives:
            raise ValueError('unexpected negative count')
        if len(row['negative_doc_ids']) != negatives:
            raise ValueError('unexpected negative id count')
        query_id = str(row['query_id'])
        if query_id in query_ids:
            raise ValueError('duplicate query id')
        query_ids.add(query_id)
    return rows


def candidate_texts(row: Mapping[str, Any]) -> list[str]:
    return [str(row['positive_text']), *map(str, row['negative_texts'])]


def candidate_ids(row: Mapping[str, Any]) -> list[str]:
    return [str(row['positive_doc_id']), *map(str, row['negative_doc_ids'])]


def normalize_teacher_scores(
    scores: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('teacher scores must be a finite matrix')
    low = float(np.quantile(values, 0.01))
    high = float(np.quantile(values, 0.99))
    if high - low <= 1.0e-12:
        raise ValueError('teacher score distribution is constant')
    normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
    return normalized.astype(np.float32), {
        'p01': low,
        'p99': high,
        'minimum': float(values.min()),
        'maximum': float(values.max()),
    }


def ranking_summary(scores: np.ndarray) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError('ranking scores must contain candidates')
    positive = values[:, 0]
    negatives = values[:, 1:]
    ranks = 1 + np.sum(negatives > positive[:, None], axis=1)
    ties = np.sum(negatives == positive[:, None], axis=1)
    pairwise = (
        np.sum(positive[:, None] > negatives)
        + 0.5 * np.sum(positive[:, None] == negatives)
    ) / negatives.size
    return {
        'rows': int(values.shape[0]),
        'positive_top1': float(np.mean(ranks == 1)),
        'positive_mrr': float(np.mean(1.0 / ranks)),
        'pairwise_accuracy': float(pairwise),
        'positive_rank_mean': float(np.mean(ranks)),
        'positive_rank_max': int(np.max(ranks)),
        'rows_with_ties': int(np.sum(ties > 0)),
        'row_score_std_p50': float(np.median(np.std(values, axis=1))),
    }


def teacher_gate(
    teacher: Mapping[str, float],
    root: Mapping[str, float],
) -> dict[str, Any]:
    top1_gain = teacher['positive_top1'] - root['positive_top1']
    pairwise_gain = (
        teacher['pairwise_accuracy'] - root['pairwise_accuracy']
    )
    checks = {
        'teacher_top1_floor': teacher['positive_top1'] >= 0.80,
        'teacher_pairwise_floor': teacher['pairwise_accuracy'] >= 0.95,
        'teacher_top1_gain': top1_gain >= 0.05,
        'teacher_pairwise_gain': pairwise_gain >= 0.01,
        'teacher_score_variance': teacher['row_score_std_p50'] > 1.0e-4,
        'eligible_fraction': teacher['positive_top1'] >= 0.80,
    }
    return {
        'pass': all(checks.values()),
        'checks': checks,
        'top1_gain': top1_gain,
        'pairwise_gain': pairwise_gain,
    }


def score_teacher(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_path: Path,
    model_kind: str,
    device: str,
    batch_size: int,
) -> np.ndarray:
    if model_kind == 'sequence_classifier':
        scores = score_sequence_classifier(
            rows,
            model_path=model_path,
            device=device,
            batch_size=batch_size,
        )
    elif model_kind == 'rankt5':
        scores = score_rankt5(
            rows,
            model_path=model_path,
            device=device,
            batch_size=batch_size,
        )
    else:  # pragma: no cover - argparse constrains this value
        raise ValueError(f'unsupported teacher kind: {model_kind}')
    return np.asarray(scores, dtype=np.float32).reshape(len(rows), -1)


def score_sequence_classifier(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_path: Path,
    device: str,
    batch_size: int,
) -> list[float]:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
    ).to(device)
    model.eval()
    pairs = [
        (str(row['query']), text)
        for row in rows
        for text in candidate_texts(row)
    ]
    scores = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            encoded = tokenizer(
                [pair[0] for pair in batch],
                [pair[1] for pair in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt',
            ).to(device)
            logits = model(**encoded).logits
            if logits.ndim != 2 or logits.shape[1] != 1:
                raise ValueError('teacher must emit one relevance logit')
            scores.extend(logits[:, 0].float().cpu().tolist())
    return scores


def score_rankt5(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_path: Path,
    device: str,
    batch_size: int,
) -> list[float]:
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = T5ForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=(torch.bfloat16 if device == 'cuda' else torch.float32),
    ).to(device)
    model.eval()
    score_token = tokenizer.convert_tokens_to_ids('<extra_id_10>')
    if score_token is None or score_token == tokenizer.unk_token_id:
        raise ValueError('RankT5 tokenizer lacks <extra_id_10>')
    texts = [
        f"Query: {row['query']} Document: {text}"
        for row in rows
        for text in candidate_texts(row)
    ]
    scores = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt',
            ).to(device)
            generated = model.generate(
                **encoded,
                max_length=2,
                return_dict_in_generate=True,
                output_scores=True,
            )
            if not generated.scores:
                raise ValueError('RankT5 returned no generation scores')
            scores.extend(
                generated.scores[0][:, score_token].float().cpu().tolist()
            )
    return scores


def score_root(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_path: Path,
    device: Any,
    row_batch_size: int,
    query_max_length: int,
    document_max_length: int,
) -> np.ndarray:
    import torch

    tokenizer, model = load_model(model_path, device)
    model.eval()
    matrices = []
    with torch.no_grad():
        for start in range(0, len(rows), row_batch_size):
            batch = rows[start:start + row_batch_size]
            query = pooled_impacts(
                model,
                tokenizer,
                [str(row['query']) for row in batch],
                device=device,
                max_length=query_max_length,
            )
            documents = pooled_impacts(
                model,
                tokenizer,
                [text for row in batch for text in candidate_texts(row)],
                device=device,
                max_length=document_max_length,
            ).reshape(len(batch), -1, query.shape[1])
            scores = torch.einsum('bv,bcv->bc', query, documents)
            matrices.append(scores.float().cpu().numpy())
    return np.concatenate(matrices, axis=0)


def write_rows(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    teacher_raw: np.ndarray,
    teacher_normalized: np.ndarray,
    root_scores: np.ndarray,
    eligible_only: bool,
) -> int:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    records = []
    for offset, row in enumerate(rows):
        eligible = int(np.argmax(teacher_raw[offset])) == 0
        if eligible_only and not eligible:
            continue
        records.append(
            {
                'query_id': str(row['query_id']),
                'query': str(row['query']),
                'candidate_doc_ids': candidate_ids(row),
                'candidate_texts': candidate_texts(row),
                'teacher_scores_raw': teacher_raw[offset].tolist(),
                'teacher_scores': teacher_normalized[offset].tolist(),
                'root_scores': root_scores[offset].tolist(),
                'teacher_positive_top1': eligible,
                'subset': str(row['subset']),
            }
        )
    parquet.write_table(
        arrow.Table.from_pylist(records),
        path,
        compression='zstd',
    )
    return len(records)


def render(payload: Mapping[str, Any]) -> str:
    teacher = payload['teacher']
    root = payload['root']
    gate = payload['gate']
    return '\n'.join(
        [
            '# M1701 Cross-Encoder Teacher Observability',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            '| Surface | Top1 | MRR | Pairwise | Median score std |',
            '| --- | ---: | ---: | ---: | ---: |',
            f"| sparse root | {root['positive_top1']:.6f} | "
            f"{root['positive_mrr']:.6f} | "
            f"{root['pairwise_accuracy']:.6f} | "
            f"{root['row_score_std_p50']:.6f} |",
            f"| cross teacher | {teacher['positive_top1']:.6f} | "
            f"{teacher['positive_mrr']:.6f} | "
            f"{teacher['pairwise_accuracy']:.6f} | "
            f"{teacher['row_score_std_p50']:.6f} |",
            '',
            f"- top1 gain: `{gate['top1_gain']:+.6f}`",
            f"- pairwise gain: `{gate['pairwise_gain']:+.6f}`",
            f"- eligible rows: `{payload['outputs']['eligible_rows']}`",
            '',
        ]
    )


def main() -> None:
    import torch

    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    if args.rows <= 0 or args.negatives != 15:
        raise ValueError('M1701 is locked to positive plus 15 negatives')
    rows = load_rows(
        args.data,
        count=args.rows,
        negatives=args.negatives,
    )
    args.output_dir.mkdir(parents=True)
    device = torch.device(
        'cpu' if args.device == 'cuda' and not torch.cuda.is_available()
        else args.device
    )
    teacher_raw = score_teacher(
        rows,
        model_path=args.teacher_model,
        model_kind=args.teacher_kind,
        device=str(device),
        batch_size=args.teacher_batch_size,
    )
    teacher_normalized, normalization = normalize_teacher_scores(teacher_raw)
    root_scores = score_root(
        rows,
        model_path=args.student_model,
        device=device,
        row_batch_size=args.root_row_batch_size,
        query_max_length=args.query_max_length,
        document_max_length=args.document_max_length,
    )
    teacher = ranking_summary(teacher_raw)
    root = ranking_summary(root_scores)
    gate = teacher_gate(teacher, root)
    all_path = args.output_dir / 'teacher-all.parquet'
    eligible_path = args.output_dir / 'teacher-eligible.parquet'
    all_rows = write_rows(
        all_path,
        rows,
        teacher_raw=teacher_raw,
        teacher_normalized=teacher_normalized,
        root_scores=root_scores,
        eligible_only=False,
    )
    eligible_rows = write_rows(
        eligible_path,
        rows,
        teacher_raw=teacher_raw,
        teacher_normalized=teacher_normalized,
        root_scores=root_scores,
        eligible_only=True,
    )
    payload = {
        'schema': SCHEMA,
        'decision': (
            'authorize_m1701_listwise_mechanism_canary'
            if gate['pass'] else 'stop_m1701_before_training'
        ),
        'config': {
            **vars(args),
            'data': source_signature(args.data),
            'student_model': str(args.student_model.resolve()),
            'teacher_model': str(args.teacher_model.resolve()),
            'device_resolved': str(device),
        },
        'normalization': normalization,
        'teacher': teacher,
        'root': root,
        'gate': gate,
        'outputs': {
            'all_rows': all_rows,
            'eligible_rows': eligible_rows,
            'eligible_fraction': eligible_rows / all_rows,
            'all': source_signature(all_path),
            'eligible': source_signature(eligible_path),
        },
    }
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(payload['decision'])


if __name__ == '__main__':
    main()
