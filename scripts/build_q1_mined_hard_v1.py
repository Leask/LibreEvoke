#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_Q1_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots',
)
DEFAULT_MINED_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1',
)
DEFAULT_FINAL_D1_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-rlt-sae-q1data-d1-old_init-b9000-full-corpus-eval-v1',
)
DEFAULT_FINAL_D1_Q96_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-rlt-sae-q1data-d1-old_init-b9000-full-corpus-q96d192-eval-v1',
)
DEFAULT_FINAL_OLD_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-rlt-sae-q1-m329-old-matched-q32d64-full-corpus-eval-v1',
)
DATASETS = ('fiqa', 'nfcorpus', 'scifact')
RANKINGS_NAME = 'm311_full_corpus_latent_bm25_rankings.jsonl'
EVAL_NAME = 'm311_full_corpus_latent_bm25_eval.json'
RANKING_METHODS = (
    'bm25_latent_bm25_score_fusion',
    'latent_bm25',
    'bm25_latent_bm25_rrf',
    'bm25',
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open('a', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
            count += 1
    return count


def infer_dataset(row_id: str, metadata: dict[str, Any] | None = None) -> str:
    metadata = metadata or {}
    for key in ('dataset_id', 'dataset'):
        value = metadata.get(key)
        if value:
            return str(value)
    parts = str(row_id).split(':', 3)
    if len(parts) >= 3 and parts[0] == 'beir15':
        return parts[1]
    return ''


def row_dataset(row: dict[str, Any]) -> str:
    return infer_dataset(str(row.get('id') or ''), row.get('metadata') or {})


def ranking_path(root: Path, dataset: str, split: str | None = None) -> Path:
    candidates = []
    if split:
        candidates.append(root / split / dataset / 'eval' / RANKINGS_NAME)
        candidates.append(root / split / dataset / RANKINGS_NAME)
    candidates.append(root / dataset / 'eval' / RANKINGS_NAME)
    candidates.append(root / dataset / RANKINGS_NAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def eval_path(root: Path, dataset: str) -> Path:
    return root / dataset / 'eval' / EVAL_NAME


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def rank_map(ranking: Sequence[Sequence[Any]]) -> dict[str, int]:
    return {str(doc_id): index + 1 for index, (doc_id, _score) in enumerate(ranking)}


def score_map(ranking: Sequence[Sequence[Any]]) -> dict[str, float]:
    output: dict[str, float] = {}
    for doc_id, score in ranking:
        try:
            output[str(doc_id)] = float(score)
        except (TypeError, ValueError):
            output[str(doc_id)] = 0.0
    return output


def first_relevant_rank(row: dict[str, Any], method: str, *, k: int) -> int | None:
    relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
    if not relevant:
        return None
    for index, (doc_id, _score) in enumerate(row.get(method) or [], start=1):
        if index > k:
            break
        if str(doc_id) in relevant:
            return index
    return None


def query_metrics(row: dict[str, Any], method: str, *, k: int = 100) -> dict[str, float]:
    relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
    ranking = [str(doc_id) for doc_id, _score in row.get(method) or []]
    if not relevant:
        return {'mrr20': 0.0, 'recall100': 0.0, 'ap100': 0.0}
    mrr20 = 0.0
    hits = 0
    precision_sum = 0.0
    for index, doc_id in enumerate(ranking[:k], start=1):
        if doc_id not in relevant:
            continue
        hits += 1
        if index <= 20 and mrr20 == 0.0:
            mrr20 = 1.0 / index
        precision_sum += hits / index
    return {
        'mrr20': mrr20,
        'recall100': hits / max(1, len(relevant)),
        'ap100': precision_sum / max(1, len(relevant)),
    }


def metric_average(rows: Sequence[dict[str, float]], key: str) -> float:
    if not rows:
        return 0.0
    return sum(row[key] for row in rows) / len(rows)


def safe_symlink_or_copy(src: Path, dst: Path, *, copy_files: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            raise IsADirectoryError(f'will not replace directory: {dst}')
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src)


def make_replay_roots(args: argparse.Namespace) -> int:
    base_root = args.base_root
    document_root_base = args.document_root_base
    output_base = args.output_root
    datasets = tuple(args.datasets)
    output_base.mkdir(parents=True, exist_ok=True)
    qrels = read_json(base_root / 'quality_qrels.json')

    manifests: dict[str, dict[str, Any]] = {}
    writers: dict[str, Any] = {}
    doc_ids: dict[str, set[str]] = {dataset: set() for dataset in datasets}
    query_ids: dict[str, set[str]] = {dataset: set() for dataset in datasets}

    try:
        for dataset in datasets:
            root = output_base / dataset
            root.mkdir(parents=True, exist_ok=True)
            for filename in ('documents.jsonl', 'queries.jsonl'):
                (root / filename).write_text('', encoding='utf-8')
            writers[f'doc:{dataset}'] = (root / 'documents.jsonl').open(
                'a',
                encoding='utf-8',
            )
            writers[f'query:{dataset}'] = (root / 'queries.jsonl').open(
                'a',
                encoding='utf-8',
            )
            manifests[dataset] = {
                'base_root': str(base_root),
                'dataset': dataset,
                'documents': 0,
                'queries': 0,
                'qrel_entries': 0,
                'qrel_queries': 0,
                'split_role': args.split_role,
            }

        if document_root_base is not None:
            for dataset in datasets:
                source = document_root_base / dataset / 'documents.jsonl'
                if not source.is_file():
                    raise FileNotFoundError(f'missing document root: {source}')
                manifests[dataset]['document_root'] = str(source.parent)
                for row in iter_jsonl(source):
                    doc_id = str(row['id'])
                    writers[f'doc:{dataset}'].write(
                        json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n',
                    )
                    doc_ids[dataset].add(doc_id)
                    manifests[dataset]['documents'] += 1
        else:
            for row in iter_jsonl(base_root / 'documents.jsonl'):
                dataset = row_dataset(row)
                if dataset not in doc_ids:
                    continue
                doc_id = str(row['id'])
                writers[f'doc:{dataset}'].write(
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n',
                )
                doc_ids[dataset].add(doc_id)
                manifests[dataset]['documents'] += 1

        for row in iter_jsonl(base_root / 'queries.jsonl'):
            dataset = row_dataset(row)
            if dataset not in query_ids:
                continue
            query_id = str(row['id'])
            if query_id not in qrels:
                continue
            writers[f'query:{dataset}'].write(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n',
            )
            query_ids[dataset].add(query_id)
            manifests[dataset]['queries'] += 1
    finally:
        for handle in writers.values():
            handle.close()

    for dataset in datasets:
        filtered: dict[str, dict[str, float]] = {}
        for query_id in sorted(query_ids[dataset]):
            rels = qrels.get(query_id) or {}
            kept = {
                str(doc_id): float(value)
                for doc_id, value in rels.items()
                if str(doc_id) in doc_ids[dataset] and float(value) > 0.0
            }
            if kept:
                filtered[query_id] = kept
        manifests[dataset]['qrel_queries'] = len(filtered)
        manifests[dataset]['qrel_entries'] = sum(len(v) for v in filtered.values())
        manifests[dataset]['status'] = (
            'ready'
            if manifests[dataset]['documents'] and manifests[dataset]['qrel_queries']
            else 'empty'
        )
        write_json(output_base / dataset / 'quality_qrels.json', filtered)
        write_json(output_base / dataset / 'manifest.json', manifests[dataset])

    manifest = {
        'base_root': str(base_root),
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'datasets': manifests,
        'document_root_base': str(document_root_base) if document_root_base else None,
        'output_root': str(output_base),
        'split_role': args.split_role,
    }
    write_json(output_base / 'manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def load_rankings(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {str(row['query_id']): row for row in iter_jsonl(path)}


def diagnose_final_m311(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'datasets': {},
        'd1_root': str(args.d1_root),
        'old_root': str(args.old_root),
        'q96_root': str(args.q96_root),
    }
    lines: list[str] = [
        '# Q1-DATA-MINED-HARD-v1 H0 Diagnostic',
        '',
        '## q32/q96 Plumbing',
        '',
    ]
    for dataset in args.datasets:
        d1_eval = eval_path(args.d1_root, dataset)
        q96_eval = eval_path(args.q96_root, dataset)
        old_eval = eval_path(args.old_root, dataset)
        d1_rankings_path = ranking_path(args.d1_root, dataset)
        q96_rankings_path = ranking_path(args.q96_root, dataset)
        old_rankings_path = ranking_path(args.old_root, dataset)
        dataset_payload: dict[str, Any] = {
            'paths': {
                'd1_eval': str(d1_eval),
                'd1_rankings': str(d1_rankings_path),
                'old_eval': str(old_eval),
                'old_rankings': str(old_rankings_path),
                'q96_eval': str(q96_eval),
                'q96_rankings': str(q96_rankings_path),
            },
        }
        if d1_rankings_path.is_file() and q96_rankings_path.is_file():
            dataset_payload['q32_q96_rankings_same_md5'] = (
                file_md5(d1_rankings_path) == file_md5(q96_rankings_path)
            )
        if d1_eval.is_file() and q96_eval.is_file():
            d1_config = read_json(d1_eval).get('config') or {}
            q96_config = read_json(q96_eval).get('config') or {}
            dataset_payload['q32_config'] = {
                'doc_active_k': d1_config.get('doc_active_k'),
                'query_active_k': d1_config.get('query_active_k'),
            }
            dataset_payload['q96_config'] = {
                'doc_active_k': q96_config.get('doc_active_k'),
                'query_active_k': q96_config.get('query_active_k'),
            }
            dataset_payload['q32_q96_metrics_same'] = (
                read_json(d1_eval).get('metrics') == read_json(q96_eval).get('metrics')
            )

        d1_rows = load_rankings(d1_rankings_path)
        old_rows = load_rankings(old_rankings_path)
        common_query_ids = sorted(set(d1_rows) & set(old_rows))
        deltas: list[dict[str, float]] = []
        false_positive_sources = Counter()
        top_false_docs = Counter()
        before_positive = 0
        for query_id in common_query_ids:
            d1_row = d1_rows[query_id]
            old_row = old_rows[query_id]
            d1_metrics = query_metrics(
                d1_row,
                'bm25_latent_bm25_score_fusion',
            )
            old_metrics = query_metrics(
                old_row,
                'bm25_latent_bm25_score_fusion',
            )
            deltas.append({
                key: d1_metrics[key] - old_metrics[key]
                for key in ('mrr20', 'recall100', 'ap100')
            })
            relevant = {str(doc_id) for doc_id in d1_row.get('relevant') or []}
            first_pos = first_relevant_rank(
                d1_row,
                'bm25_latent_bm25_score_fusion',
                k=100,
            )
            bm25_top20 = set(rank_map(d1_row.get('bm25') or []).keys())
            latent_top20 = {
                str(doc_id)
                for doc_id, _score in (d1_row.get('latent_bm25') or [])[:20]
            }
            bm25_top20 = {
                str(doc_id)
                for doc_id, _score in (d1_row.get('bm25') or [])[:20]
            }
            for index, (doc_id, _score) in enumerate(
                (d1_row.get('bm25_latent_bm25_score_fusion') or [])[:20],
                start=1,
            ):
                doc_id = str(doc_id)
                if doc_id in relevant:
                    continue
                top_false_docs[doc_id] += 1
                if first_pos is None or index < first_pos:
                    before_positive += 1
                if doc_id in bm25_top20:
                    false_positive_sources['bm25_top20'] += 1
                if doc_id in latent_top20:
                    false_positive_sources['latent_top20'] += 1
                if doc_id in bm25_top20 and doc_id in latent_top20:
                    false_positive_sources['bm25_and_latent_top20'] += 1
        dataset_payload['query_delta'] = {
            'common_queries': len(common_query_ids),
            'mean_ap100_delta': metric_average(deltas, 'ap100'),
            'mean_mrr20_delta': metric_average(deltas, 'mrr20'),
            'mean_recall100_delta': metric_average(deltas, 'recall100'),
            'mrr20_improved_queries': sum(1 for row in deltas if row['mrr20'] > 0),
            'mrr20_regressed_queries': sum(1 for row in deltas if row['mrr20'] < 0),
        }
        dataset_payload['false_positive_audit'] = {
            'before_first_positive_top20_count': before_positive,
            'source_counts': dict(false_positive_sources),
            'top_false_docs': top_false_docs.most_common(20),
        }
        payload['datasets'][dataset] = dataset_payload

    lines.append(
        'q96/d192 artifacts used wider post-hoc clip parameters, but the '
        'rankings are byte-identical to q32/d64 for all available datasets. '
        'This is consistent with the checkpoint fixed TopK being q32/d64, so '
        'wider eval-time clipping cannot add atoms.',
    )
    lines.append('')
    lines.append('## D1 vs Old Reference')
    lines.append('')
    lines.append('| Dataset | Common Q | MRR@20 Δ | MAP@100 Δ | R@100 Δ | MRR Improved | MRR Regressed |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|')
    for dataset, info in payload['datasets'].items():
        delta = info['query_delta']
        lines.append(
            '| {dataset} | {q} | {mrr:.6f} | {ap:.6f} | {rec:.6f} | {imp} | {reg} |'.format(
                dataset=dataset,
                q=delta['common_queries'],
                mrr=delta['mean_mrr20_delta'],
                ap=delta['mean_ap100_delta'],
                rec=delta['mean_recall100_delta'],
                imp=delta['mrr20_improved_queries'],
                reg=delta['mrr20_regressed_queries'],
            ),
        )
    lines.append('')
    lines.append('## False-Positive Contribution Audit')
    lines.append('')
    for dataset, info in payload['datasets'].items():
        audit = info['false_positive_audit']
        lines.append(f'### {dataset}')
        lines.append('')
        lines.append(
            f"- top20 non-positive docs before first positive: "
            f"{audit['before_first_positive_top20_count']}",
        )
        lines.append(f"- source counts: `{audit['source_counts']}`")
        lines.append(f"- top repeated false docs: `{audit['top_false_docs'][:5]}`")
        lines.append('')
    write_json(args.output_json, payload)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def load_id_set(path: Path) -> set[str]:
    ids = set()
    if not path.is_file():
        return ids
    for row in iter_jsonl(path):
        ids.add(str(row['id']))
    return ids


def merge_documents(
    *,
    base_root: Path,
    output_root: Path,
    extra_document_root_base: Path | None,
    datasets: Sequence[str],
) -> set[str]:
    output_path = output_root / 'documents.jsonl'
    if output_path.exists() or output_path.is_symlink():
        if output_path.is_dir() and not output_path.is_symlink():
            raise IsADirectoryError(f'will not replace directory: {output_path}')
        output_path.unlink()
    seen: set[str] = set()
    with output_path.open('w', encoding='utf-8') as handle:
        for row in iter_jsonl(base_root / 'documents.jsonl'):
            doc_id = str(row['id'])
            if doc_id in seen:
                continue
            seen.add(doc_id)
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        if extra_document_root_base is not None:
            for dataset in datasets:
                source = extra_document_root_base / dataset / 'documents.jsonl'
                if not source.is_file():
                    raise FileNotFoundError(f'missing extra document root: {source}')
                for row in iter_jsonl(source):
                    doc_id = str(row['id'])
                    if doc_id in seen:
                        continue
                    seen.add(doc_id)
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    return seen


def load_base_candidate_docs(path: Path) -> dict[str, list[str]]:
    by_query: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    if not path.is_file():
        return {}
    for row in iter_jsonl(path):
        query_id = str(row.get('query_id') or '')
        if not query_id:
            continue
        for doc_id_value in row.get('candidate_doc_ids') or []:
            doc_id = str(doc_id_value)
            if doc_id in seen[query_id]:
                continue
            seen[query_id].add(doc_id)
            by_query[query_id].append(doc_id)
    return dict(by_query)


def dataset_weight(dataset: str, category: str) -> float:
    if category == 'already_good_retention':
        return 0.45 if dataset != 'nfcorpus' else 0.30
    base = 1.45
    if category == 'missed_positive':
        base = 1.70
    if dataset in {'fiqa', 'scifact'}:
        base += 0.25
    if dataset == 'nfcorpus':
        base *= 0.65
    return round(base, 4)


def parse_category_weights(values: Sequence[str]) -> dict[str, float]:
    output: dict[str, float] = {}
    valid = {'already_good_retention', 'high_score_false_positive', 'missed_positive'}
    for value in values:
        if '=' not in value:
            raise ValueError(f'category weight must be CATEGORY=WEIGHT, got {value!r}')
        category, weight_s = value.split('=', 1)
        category = category.strip()
        if category not in valid:
            raise ValueError(f'unknown category for weight override: {category!r}')
        output[category] = float(weight_s)
    return output


def parse_dataset_weights(values: Sequence[str]) -> dict[str, float]:
    output: dict[str, float] = {}
    valid = set(DATASETS)
    for value in values:
        if '=' not in value:
            raise ValueError(f'dataset weight must be DATASET=WEIGHT, got {value!r}')
        dataset, weight_s = value.split('=', 1)
        dataset = dataset.strip()
        if dataset not in valid:
            raise ValueError(f'unknown dataset for weight override: {dataset!r}')
        output[dataset] = float(weight_s)
    return output


def parse_dataset_limits(values: Sequence[str]) -> dict[str, int]:
    output: dict[str, int] = {}
    valid = set(DATASETS)
    for value in values:
        if '=' not in value:
            raise ValueError(f'dataset limit must be DATASET=COUNT, got {value!r}')
        dataset, count_s = value.split('=', 1)
        dataset = dataset.strip()
        if dataset not in valid:
            raise ValueError(f'unknown dataset for limit override: {dataset!r}')
        count = int(count_s)
        if count < 0:
            raise ValueError(f'dataset limit must be non-negative: {value!r}')
        output[dataset] = count
    return output


def adjusted_row_weight(
    args: argparse.Namespace,
    dataset: str,
    category: str,
    category_weight_overrides: dict[str, float],
    dataset_weight_overrides: dict[str, float],
) -> float:
    weight = category_weight_overrides.get(category, dataset_weight(dataset, category))
    weight *= dataset_weight_overrides.get(dataset, 1.0)
    weight *= args.row_weight_scale
    if args.max_row_weight > 0:
        weight = min(weight, args.max_row_weight)
    return round(weight, 4)


def d1_method_count(meta: dict[str, Any]) -> int:
    return sum(
        1
        for method in RANKING_METHODS
        if meta.get(f'd1_{method}_rank') is not None
    )


def hard_doc_allowed(
    meta: dict[str, Any],
    *,
    first_positive_rank: int | None,
    args: argparse.Namespace,
) -> bool:
    fusion_rank = meta.get('d1_bm25_latent_bm25_score_fusion_rank')
    if args.hard_doc_before_positive_only:
        if first_positive_rank is None:
            return False
        if fusion_rank is None or int(fusion_rank) >= int(first_positive_rank):
            return False
    if args.hard_doc_max_d1_fusion_rank > 0:
        if fusion_rank is None or int(fusion_rank) > int(args.hard_doc_max_d1_fusion_rank):
            return False
    if d1_method_count(meta) < int(args.hard_doc_min_d1_method_count):
        return False
    return True


def select_positive_docs(
    qrels: dict[str, float],
    ranking_rows: Sequence[dict[str, Any]],
    *,
    max_positives: int,
) -> list[str]:
    positives = {str(doc_id) for doc_id, value in qrels.items() if float(value) > 0.0}
    ranked: list[str] = []
    for row in ranking_rows:
        for method in RANKING_METHODS:
            for doc_id, _score in row.get(method) or []:
                doc_id = str(doc_id)
                if doc_id in positives and doc_id not in ranked:
                    ranked.append(doc_id)
    for doc_id in sorted(positives):
        if doc_id not in ranked:
            ranked.append(doc_id)
    return ranked[:max_positives]


def build_hard_doc_pool(
    d1_row: dict[str, Any],
    old_row: dict[str, Any] | None,
    relevant: set[str],
    *,
    source_top_k: int,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    doc_meta: dict[str, dict[str, Any]] = defaultdict(dict)
    scores: dict[str, float] = defaultdict(float)
    first_pos = first_relevant_rank(
        d1_row,
        'bm25_latent_bm25_score_fusion',
        k=source_top_k,
    )
    for method_index, method in enumerate(RANKING_METHODS):
        for rank, (doc_id_value, score_value) in enumerate(
            (d1_row.get(method) or [])[:source_top_k],
            start=1,
        ):
            doc_id = str(doc_id_value)
            if doc_id in relevant:
                continue
            doc_meta[doc_id][f'd1_{method}_rank'] = rank
            doc_meta[doc_id][f'd1_{method}_score'] = float(score_value)
            method_weight = 4.0 if method == 'bm25_latent_bm25_score_fusion' else 2.0
            scores[doc_id] += method_weight * (source_top_k + 1 - rank) / source_top_k
            if method == 'bm25_latent_bm25_score_fusion' and (
                first_pos is None or rank < first_pos
            ):
                scores[doc_id] += 2.0
                doc_meta[doc_id]['before_first_d1_positive'] = True
    if old_row is not None:
        for method in RANKING_METHODS:
            for rank, (doc_id_value, score_value) in enumerate(
                (old_row.get(method) or [])[:source_top_k],
                start=1,
            ):
                doc_id = str(doc_id_value)
                if doc_id in relevant:
                    continue
                doc_meta[doc_id][f'old_{method}_rank'] = rank
                doc_meta[doc_id][f'old_{method}_score'] = float(score_value)
                scores[doc_id] += 0.75 * (source_top_k + 1 - rank) / source_top_k
    ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
    return ordered, dict(doc_meta)


def choose_category(d1_row: dict[str, Any]) -> str:
    first_pos = first_relevant_rank(
        d1_row,
        'bm25_latent_bm25_score_fusion',
        k=100,
    )
    if first_pos is None or first_pos > 20:
        return 'missed_positive'
    if first_pos <= 5:
        return 'already_good_retention'
    return 'high_score_false_positive'


def build_mined_root(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    base_root = args.base_root
    output_root = args.output_root
    category_weight_overrides = parse_category_weights(args.category_row_weight)
    dataset_weight_overrides = parse_dataset_weights(args.dataset_row_weight)
    max_overlay_rows_per_dataset = parse_dataset_limits(args.max_overlay_rows_per_dataset)
    include_categories = set(args.include_categories or [])
    exclude_categories = set(args.exclude_categories or [])
    output_root.mkdir(parents=True, exist_ok=True)
    if args.extra_document_root_base is not None:
        doc_ids = merge_documents(
            base_root=base_root,
            output_root=output_root,
            extra_document_root_base=args.extra_document_root_base,
            datasets=args.datasets,
        )
        for filename in ('queries.jsonl', 'quality_qrels.json'):
            if args.include_base:
                safe_symlink_or_copy(
                    base_root / filename,
                    output_root / filename,
                    copy_files=args.copy_base_files,
                )
            else:
                shutil.copy2(base_root / filename, output_root / filename)
    elif args.include_base:
        for filename in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
            safe_symlink_or_copy(
                base_root / filename,
                output_root / filename,
                copy_files=args.copy_base_files,
            )
        doc_ids = load_id_set(base_root / 'documents.jsonl')
    else:
        for filename in ('documents.jsonl', 'queries.jsonl', 'quality_qrels.json'):
            shutil.copy2(base_root / filename, output_root / filename)
        doc_ids = load_id_set(output_root / 'documents.jsonl')

    qrels = read_json(base_root / 'quality_qrels.json')
    query_ids = load_id_set(base_root / 'queries.jsonl')
    heldout_ids = load_id_set(args.heldout_root / 'queries.jsonl') if args.heldout_root else set()
    base_candidate_docs = load_base_candidate_docs(base_root / 'candidate_rows.jsonl')

    candidate_path = output_root / 'candidate_rows.jsonl'
    candidate_path.write_text('', encoding='utf-8')
    base_rows = 0
    if args.include_base:
        with (base_root / 'candidate_rows.jsonl').open(encoding='utf-8') as src:
            with candidate_path.open('a', encoding='utf-8') as dst:
                for line in src:
                    if line.strip():
                        dst.write(line)
                        base_rows += 1

    counts = Counter()
    per_dataset = defaultdict(Counter)
    skipped = Counter()
    overlay_rows: list[dict[str, Any]] = []
    leakage_query_overlap = 0
    missing_doc_candidates = 0
    old_rankings_present = False
    row_index = 0
    for dataset in args.datasets:
        d1_path = ranking_path(args.rankings_root, dataset, args.rankings_split)
        old_path = (
            ranking_path(args.old_rankings_root, dataset, args.rankings_split)
            if args.old_rankings_root
            else Path()
        )
        d1_rows = load_rankings(d1_path)
        old_rows = load_rankings(old_path) if old_path and old_path.is_file() else {}
        old_rankings_present = old_rankings_present or bool(old_rows)
        if not d1_rows:
            skipped[f'missing_rankings:{dataset}'] += 1
            continue
        for query_id in sorted(d1_rows):
            if len(overlay_rows) >= args.max_overlay_rows > 0:
                break
            if query_id not in query_ids:
                skipped['query_not_in_base_root'] += 1
                continue
            if query_id in heldout_ids:
                leakage_query_overlap += 1
                skipped['heldout_query_overlap'] += 1
                continue
            rels = {
                str(doc_id): float(value)
                for doc_id, value in (qrels.get(query_id) or {}).items()
                if float(value) > 0.0 and str(doc_id) in doc_ids
            }
            if not rels:
                skipped['no_positive_qrel_in_base_docs'] += 1
                continue
            d1_row = d1_rows[query_id]
            category = choose_category(d1_row)
            if include_categories and category not in include_categories:
                skipped[f'category_not_included:{category}'] += 1
                continue
            if category in exclude_categories:
                skipped[f'category_excluded:{category}'] += 1
                continue
            if (
                dataset in max_overlay_rows_per_dataset
                and sum(per_dataset[dataset].values()) >= max_overlay_rows_per_dataset[dataset]
            ):
                skipped[f'dataset_overlay_limit:{dataset}'] += 1
                continue
            old_row = old_rows.get(query_id)
            if args.require_old_reference and old_row is None:
                skipped['missing_required_old_reference'] += 1
                continue
            if (
                old_row is not None
                and args.max_d1_vs_old_mrr20_delta is not None
            ):
                d1_mrr = query_metrics(
                    d1_row,
                    'bm25_latent_bm25_score_fusion',
                )['mrr20']
                old_mrr = query_metrics(
                    old_row,
                    'bm25_latent_bm25_score_fusion',
                )['mrr20']
                if d1_mrr - old_mrr > float(args.max_d1_vs_old_mrr20_delta):
                    skipped['d1_not_regressed_vs_old_mrr20'] += 1
                    continue
            relevant = set(rels)
            positives = select_positive_docs(
                rels,
                [row for row in (d1_row, old_row) if row is not None],
                max_positives=args.max_positives_per_row,
            )
            if not positives:
                skipped['no_selected_positive'] += 1
                continue
            hard_docs, hard_meta = build_hard_doc_pool(
                d1_row,
                old_row,
                relevant,
                source_top_k=args.source_top_k,
            )
            fallback_docs = base_candidate_docs.get(query_id, [])
            retained: list[str] = []
            first_pos_rank = first_relevant_rank(
                d1_row,
                'bm25_latent_bm25_score_fusion',
                k=args.source_top_k,
            )
            for doc_id in positives:
                if doc_id in doc_ids and doc_id not in retained:
                    retained.append(doc_id)
            for doc_id in [*hard_docs, *fallback_docs]:
                if len(retained) >= args.candidate_k:
                    break
                if doc_id in relevant or doc_id in retained:
                    continue
                if doc_id in hard_meta and not hard_doc_allowed(
                    hard_meta[doc_id],
                    first_positive_rank=first_pos_rank,
                    args=args,
                ):
                    skipped['hard_doc_quality_filter'] += 1
                    continue
                if doc_id not in doc_ids:
                    missing_doc_candidates += 1
                    continue
                retained.append(doc_id)
            if len(retained) < args.candidate_k:
                skipped['short_candidates_after_union'] += 1
                continue
            retained = retained[:args.candidate_k]
            rng.shuffle(retained)
            labels = [rels.get(doc_id, 0.0) for doc_id in retained]
            if not any(value > 0.0 for value in labels):
                skipped['no_positive_after_shuffle'] += 1
                continue
            row_weight = adjusted_row_weight(
                args,
                dataset,
                category,
                category_weight_overrides,
                dataset_weight_overrides,
            )
            d1_bm25 = score_map(d1_row.get('bm25') or [])
            d1_fusion = score_map(d1_row.get('bm25_latent_bm25_score_fusion') or [])
            d1_latent = score_map(d1_row.get('latent_bm25') or [])
            first_pos_rank = first_relevant_rank(
                d1_row,
                'bm25_latent_bm25_score_fusion',
                k=args.source_top_k,
            )
            mined_doc_meta = {
                doc_id: hard_meta.get(doc_id, {})
                for doc_id in retained
                if doc_id not in relevant
            }
            row = {
                'bm25_scores': [d1_bm25.get(doc_id, 0.0) for doc_id in retained],
                'candidate_doc_ids': retained,
                'dense_scores': [d1_fusion.get(doc_id, 0.0) for doc_id in retained],
                'embedding_status': 'pplx_embedding_reused',
                'id': f'q1-mined-hard-v1:{args.leakage_role}:{dataset}:{row_index}:{query_id}',
                'labels': labels,
                'mined_from_split': args.leakage_role,
                'q1_mined_hard_v1': {
                    'atom_ids_top_contrib': [],
                    'bm25_rank': min(
                        (
                            int(meta.get('d1_bm25_rank'))
                            for meta in mined_doc_meta.values()
                            if meta.get('d1_bm25_rank') is not None
                        ),
                        default=None,
                    ),
                    'candidate_k': args.candidate_k,
                    'dataset_id': dataset,
                    'd1_rank': first_pos_rank,
                    'failure_type': category,
                    'full_corpus_rank_source': [
                        method
                        for method in RANKING_METHODS
                        if d1_row.get(method)
                    ],
                    'hard_negative_count': int(sum(1 for value in labels if value <= 0.0)),
                    'hard_negative_type': category,
                    'head_atom_ratio': None,
                    'judgment_status': 'unjudged_negatives_assumed_nonpositive',
                    'known_positive_rank': first_pos_rank,
                    'mined_from_run': str(args.rankings_root),
                    'nonpositive_doc_rank_metadata': mined_doc_meta,
                    'old_reference_available': old_row is not None,
                    'old_reference_rank': (
                        first_relevant_rank(
                            old_row,
                            'bm25_latent_bm25_score_fusion',
                            k=args.source_top_k,
                        )
                        if old_row is not None
                        else None
                    ),
                    'positive_count': int(sum(1 for value in labels if value > 0.0)),
                    'row_weight': row_weight,
                },
                'query_id': query_id,
                'row_category': f'mined_hard:{category}',
                'row_weight': row_weight,
                'sae_scores': [d1_latent.get(doc_id, 0.0) for doc_id in retained],
                'source_family': f'q1_mined_hard_v1:{dataset}:{category}',
                'split': args.output_split,
            }
            overlay_rows.append(row)
            counts[category] += 1
            per_dataset[dataset][category] += 1
            row_index += 1
        if len(overlay_rows) >= args.max_overlay_rows > 0:
            break
    overlay_count = append_jsonl(candidate_path, overlay_rows)
    manifest = {
        'base_root': str(base_root),
        'base_rows': base_rows,
        'candidate_k': args.candidate_k,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'datasets': {dataset: dict(counter) for dataset, counter in per_dataset.items()},
            'category_filters': {
                'category_row_weight': category_weight_overrides,
                'dataset_row_weight': dataset_weight_overrides,
                'exclude_categories': sorted(exclude_categories),
                'hard_doc_before_positive_only': bool(args.hard_doc_before_positive_only),
                'hard_doc_max_d1_fusion_rank': int(args.hard_doc_max_d1_fusion_rank),
                'hard_doc_min_d1_method_count': int(args.hard_doc_min_d1_method_count),
                'include_categories': sorted(include_categories),
                'max_d1_vs_old_mrr20_delta': args.max_d1_vs_old_mrr20_delta,
                'max_row_weight': args.max_row_weight,
                'max_overlay_rows_per_dataset': max_overlay_rows_per_dataset,
                'require_old_reference': bool(args.require_old_reference),
                'row_weight_scale': args.row_weight_scale,
            },
        'heldout_query_overlap': leakage_query_overlap,
        'include_base': bool(args.include_base),
        'extra_document_root_base': (
            str(args.extra_document_root_base)
            if args.extra_document_root_base is not None
            else None
        ),
        'output_documents': len(doc_ids),
        'missing_doc_candidates_seen': missing_doc_candidates,
        'old_rankings_present': old_rankings_present,
        'output_root': str(output_root),
        'overlay_rows': overlay_count,
        'rankings_root': str(args.rankings_root),
        'row_categories': dict(counts),
        'skipped': dict(skipped),
        'total_candidate_rows': base_rows + overlay_count,
    }
    write_json(output_root / 'q1_mined_hard_v1_manifest.json', manifest)
    audit_lines = [
        '# Q1-DATA-MINED-HARD-v1 Root Audit',
        '',
        f'- output_root: `{output_root}`',
        f'- base_root: `{base_root}`',
        f'- base_rows: {base_rows}',
        f'- overlay_rows: {overlay_count}',
        f'- total_candidate_rows: {base_rows + overlay_count}',
        f'- heldout_query_overlap: {leakage_query_overlap}',
        f'- old_rankings_present: {old_rankings_present}',
        '',
        '## Categories',
        '',
    ]
    for key, value in counts.most_common():
        audit_lines.append(f'- {key}: {value}')
    audit_lines.extend(['', '## Datasets', ''])
    for dataset, counter in sorted(per_dataset.items()):
        audit_lines.append(f'- {dataset}: {dict(counter)}')
    audit_lines.extend(['', '## Skipped', ''])
    for key, value in skipped.most_common():
        audit_lines.append(f'- {key}: {value}')
    (output_root / 'q1_mined_hard_v1_audit.md').write_text(
        '\n'.join(audit_lines) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build and audit Q1-DATA-MINED-HARD-v1 artifacts.',
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    replay = subparsers.add_parser(
        'make-replay-roots',
        help='Filter a Q1 split root into per-dataset full-corpus replay roots.',
    )
    replay.add_argument('--base-root', type=Path, required=True)
    replay.add_argument(
        '--document-root-base',
        type=Path,
        default=None,
        help=(
            'Optional directory containing {dataset}/documents.jsonl. When set, '
            'queries/qrels come from --base-root but documents come from this '
            'full-corpus source.'
        ),
    )
    replay.add_argument('--output-root', type=Path, required=True)
    replay.add_argument('--split-role', required=True)
    replay.add_argument('--datasets', nargs='+', default=list(DATASETS))
    replay.set_defaults(func=make_replay_roots)

    diag = subparsers.add_parser(
        'diagnose-final-m311',
        help='Build H0 diagnostics from final M311 full-corpus artifacts.',
    )
    diag.add_argument('--d1-root', type=Path, default=DEFAULT_FINAL_D1_ROOT)
    diag.add_argument('--q96-root', type=Path, default=DEFAULT_FINAL_D1_Q96_ROOT)
    diag.add_argument('--old-root', type=Path, default=DEFAULT_FINAL_OLD_ROOT)
    diag.add_argument(
        '--output-json',
        type=Path,
        default=DEFAULT_MINED_ROOT / 'h0_diagnostic' / 'h0_diagnostic.json',
    )
    diag.add_argument(
        '--output-md',
        type=Path,
        default=DEFAULT_MINED_ROOT / 'h0_diagnostic' / 'h0_diagnostic.md',
    )
    diag.add_argument('--datasets', nargs='+', default=list(DATASETS))
    diag.set_defaults(func=diagnose_final_m311)

    build = subparsers.add_parser(
        'build-mined-root',
        help='Append mined hard-negative rows to a Q1 candidate root.',
    )
    build.add_argument('--base-root', type=Path, required=True)
    build.add_argument('--output-root', type=Path, required=True)
    build.add_argument('--rankings-root', type=Path, required=True)
    build.add_argument('--rankings-split', default='')
    build.add_argument('--old-rankings-root', type=Path, default=None)
    build.add_argument('--heldout-root', type=Path, default=None)
    build.add_argument(
        '--extra-document-root-base',
        type=Path,
        default=None,
        help=(
            'Optional directory containing {dataset}/documents.jsonl to merge '
            'into the output root. Use this when rankings were mined against '
            'official full-corpus docs but the base Q1 root has partial docs.'
        ),
    )
    build.add_argument('--leakage-role', required=True)
    build.add_argument('--output-split', required=True)
    build.add_argument('--datasets', nargs='+', default=list(DATASETS))
    build.add_argument('--candidate-k', type=int, default=80)
    build.add_argument('--source-top-k', type=int, default=200)
    build.add_argument('--max-positives-per-row', type=int, default=8)
    build.add_argument('--max-overlay-rows', type=int, default=0)
    build.add_argument(
        '--include-categories',
        nargs='+',
        choices=['already_good_retention', 'high_score_false_positive', 'missed_positive'],
        default=None,
        help='Only append mined rows whose failure_type is in this set.',
    )
    build.add_argument(
        '--exclude-categories',
        nargs='+',
        choices=['already_good_retention', 'high_score_false_positive', 'missed_positive'],
        default=[],
        help='Skip mined rows whose failure_type is in this set.',
    )
    build.add_argument(
        '--row-weight-scale',
        type=float,
        default=1.0,
        help='Multiply mined overlay row_weight values after category defaults/overrides.',
    )
    build.add_argument(
        '--max-row-weight',
        type=float,
        default=0.0,
        help='Cap mined overlay row_weight values when greater than zero.',
    )
    build.add_argument(
        '--dataset-row-weight',
        action='append',
        default=[],
        metavar='DATASET=WEIGHT',
        help='Multiply mined overlay row_weight for one dataset, repeatable.',
    )
    build.add_argument(
        '--max-overlay-rows-per-dataset',
        action='append',
        default=[],
        metavar='DATASET=COUNT',
        help='Limit mined overlay rows for one dataset, repeatable.',
    )
    build.add_argument(
        '--hard-doc-before-positive-only',
        action='store_true',
        help='Keep mined hard docs only when their D1 fusion rank is before the first positive.',
    )
    build.add_argument(
        '--hard-doc-max-d1-fusion-rank',
        type=int,
        default=0,
        help='Drop mined hard docs with D1 fusion rank above this value; zero disables.',
    )
    build.add_argument(
        '--hard-doc-min-d1-method-count',
        type=int,
        default=1,
        help='Require a mined hard doc to appear in at least this many D1 ranking methods.',
    )
    build.add_argument(
        '--require-old-reference',
        action='store_true',
        help='Skip mined rows when no old-reference full-corpus row is available.',
    )
    build.add_argument(
        '--max-d1-vs-old-mrr20-delta',
        type=float,
        default=None,
        help=(
            'Only keep queries whose D1 MRR@20 minus old-reference MRR@20 is '
            'at most this value. Use 0.0 to keep only non-improvements.'
        ),
    )
    build.add_argument(
        '--category-row-weight',
        action='append',
        default=[],
        metavar='CATEGORY=WEIGHT',
        help='Override a mined category row_weight, repeatable.',
    )
    build.add_argument('--seed', type=int, default=4201)
    build.add_argument('--include-base', action=argparse.BooleanOptionalAction, default=True)
    build.add_argument('--copy-base-files', action='store_true')
    build.set_defaults(func=build_mined_root)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
