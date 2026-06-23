#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_INPUT_DIR = Path(
    'docs/research-reports/q2-stageb-b16-llm-pseudo-smoke-dataset-v1',
)
DEFAULT_OUTPUT_JSON = Path(
    'docs/research-reports/q2-stageb-b16-weakpair-smoke-plan.json',
)
DEFAULT_OUTPUT_MD = Path(
    'docs/research-reports/q2-stageb-b16-weakpair-smoke-plan.zh.md',
)

TRAIN_SCRIPT = Path('scripts/research_sae_m130_bm25sae_stage_b_train.py')
BANK_LOADER_SCRIPT = Path('scripts/research_sae_m109_diffsae_aligned_train.py')
OLDPOS_INJECTION_SCRIPT = Path(
    'scripts/research_sae_q2_a2_build_oldpos_injection_root.py',
)
OLDONLY_OVERLAY_SCRIPT = Path(
    'scripts/research_sae_q2_a2_build_oldonly_overlay_root.py',
)
TEACHER_V2_SCRIPT = Path('scripts/research_sae_m330_teacher_v2_rows.py')
WEAKSHAPE_SCRIPT = Path('scripts/research_sae_mteb_weakshape_candidate_root.py')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare a CPU-only weak-pair repair smoke plan. This script does '
            'not build a training root and does not start training.'
        ),
    )
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument('--output-json', type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument('--output-md', type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def field_presence(rows: list[dict[str, Any]], fields: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for field in fields:
        counts[field] = sum(1 for row in rows if field in row and row[field] is not None)
    return counts


def value_counts(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts[str(row.get(field) or 'unknown')] += 1
    return dict(sorted(counts.items()))


def weak_pair_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pair_ids = [str(row.get('pair_id') or '') for row in rows]
    query_ids = [str(row.get('query_id') or '') for row in rows]
    positive_doc_ids = [str(row.get('positive_doc_id') or '') for row in rows]
    negative_doc_ids = [str(row.get('negative_doc_id') or '') for row in rows]
    required_pair_fields = [
        'pair_id',
        'query_id',
        'positive_doc_id',
        'negative_doc_id',
        'pseudo_label',
        'confidence',
    ]
    candidate_root_fields = [
        'id',
        'query_id',
        'candidate_doc_ids',
        'labels',
        'dense_scores',
        'bm25_scores',
        'old_teacher_pairwise_preferences',
        'query_embedding',
        'doc_embeddings',
    ]
    return {
        'row_count': len(rows),
        'unique_pair_ids': len(set(pair_ids)),
        'unique_query_ids': len(set(query_ids)),
        'unique_positive_doc_ids': len(set(positive_doc_ids)),
        'unique_negative_doc_ids': len(set(negative_doc_ids)),
        'dataset_counts': value_counts(rows, 'dataset'),
        'compare_label_counts': value_counts(rows, 'compare_label'),
        'pseudo_label_counts': value_counts(rows, 'pseudo_label'),
        'required_weak_pair_field_presence': field_presence(
            rows,
            required_pair_fields,
        ),
        'candidate_root_field_presence': field_presence(rows, candidate_root_fields),
        'all_pairs_have_positive_and_negative_doc_ids': all(
            row.get('query_id')
            and row.get('positive_doc_id')
            and row.get('negative_doc_id')
            for row in rows
        ),
    }


def line_ref(path: Path, pattern: str) -> str:
    if not path.exists():
        return str(path)
    for index, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if pattern in line:
            return f'{path}:{index}'
    return str(path)


def build_plan(input_dir: Path) -> dict[str, Any]:
    weak_pairs_path = input_dir / 'weak_pairs.jsonl'
    manifest_path = input_dir / 'manifest.json'
    rows = list(iter_jsonl(weak_pairs_path))
    manifest = read_json(manifest_path)
    stats = weak_pair_stats(rows)

    mandatory_candidate_root_fields = [
        'candidate_rows.jsonl',
        'queries.jsonl with embedding for every query_id',
        'documents.jsonl with embedding for every candidate_doc_ids entry',
        'candidate row field: candidate_doc_ids length >= candidate_k',
        'candidate row field: labels with at least one positive inside candidate_k',
        'candidate row field: dense_scores length >= candidate_k',
        'candidate row field: bm25_scores length >= candidate_k',
        'candidate row field: old_teacher_pairwise_preferences with positive_index/negative_index pairs',
    ]
    missing_for_direct_training = [
        'No candidate_rows.jsonl candidate root is provided by the weak-pair input.',
        'weak_pairs.jsonl has positive_doc_id/negative_doc_id but no row-local candidate_doc_ids array.',
        'weak_pairs.jsonl has no labels array placing positives/negatives at candidate indices.',
        'weak_pairs.jsonl has no dense_scores or bm25_scores arrays required by load_candidate_bank.',
        'weak_pairs.jsonl has no query/document embedding records required by load_candidate_bank.',
        'weak_pairs.jsonl has no old_teacher_pairwise_preferences; positive/negative doc ids must first be resolved to row-local indices.',
    ]

    ready_for_training = False
    recommended_path = {
        'approach': 'augment_existing_candidate_root',
        'summary': (
            'Use the weak pairs only as repair preferences. Start from a complete '
            'candidate root that already has embeddings, candidate_doc_ids, labels, '
            'dense_scores and bm25_scores; then attach bounded '
            'old_teacher_pairwise_preferences after verifying each weak positive '
            'and weak negative doc is present in the same row or after a safe '
            'candidate-row injection pass.'
        ),
        'steps': [
            'Choose the exact StageB B16 base train candidate root and candidate_k.',
            'Scan candidate_rows.jsonl for matching query_id rows and locate positive_doc_id and negative_doc_id inside candidate_doc_ids.',
            'For pairs where both docs are present in the same row, append old_teacher_pairwise_preferences entries using positive_index and negative_index.',
            'For pairs where a doc is missing, do not synthesize embeddings in this smoke step; first look up corpus embeddings/candidate rows or use a conservative injection builder.',
            'Keep the LLM pseudo label out of official qrels and mark the root as weak-label smoke only.',
            'Run a CPU preflight/load_candidate_bank dry-run before any GPU training command.',
        ],
    }
    reusable_scripts = [
        {
            'path': str(OLDPOS_INJECTION_SCRIPT),
            'reuse': 'partial',
            'reason': (
                'Useful pattern for conservative candidate-row injection and for '
                'preserving bm25_scores/dense_scores/embedding_status, but it is '
                'designed around old qrel positives and existing roots, not raw '
                'LLM weak pairs.'
            ),
        },
        {
            'path': str(OLDONLY_OVERLAY_SCRIPT),
            'reuse': 'partial',
            'reason': (
                'Useful pattern for overlay rows and metadata flags. It explicitly '
                'leaves pairwise preferences empty, so it is not enough for '
                '--loss-row-pairwise-preference by itself.'
            ),
        },
        {
            'path': str(TEACHER_V2_SCRIPT),
            'reuse': 'format_reference',
            'reason': (
                'Shows the active old_teacher_pairwise_preferences schema consumed '
                'by training: positive_index and negative_index plus optional '
                'diagnostic margins/doc ids.'
            ),
        },
        {
            'path': str(WEAKSHAPE_SCRIPT),
            'reuse': 'format_reference',
            'reason': (
                'Shows another candidate-root builder that writes compatible '
                'candidate rows and optional old_teacher_pairwise_preferences.'
            ),
        },
    ]
    code_findings = {
        'loss_flag': {
            'reference': line_ref(TRAIN_SCRIPT, '--loss-row-pairwise-preference'),
            'finding': (
                '--loss-row-pairwise-preference only activates a loss over tensors '
                'already loaded from candidate rows.'
            ),
        },
        'loss_function': {
            'reference': line_ref(TRAIN_SCRIPT, 'def explicit_row_pairwise_preference_loss'),
            'finding': (
                'The loss consumes positive_index, negative_index and mask; it '
                'does not read doc ids or weak_pairs directly.'
            ),
        },
        'loader_preferences': {
            'reference': line_ref(BANK_LOADER_SCRIPT, "row.get('old_teacher_pairwise_preferences')"),
            'finding': (
                'load_candidate_bank reads row["old_teacher_pairwise_preferences"] '
                'and keeps only valid row-local positive_index/negative_index pairs.'
            ),
        },
        'loader_required_fields': {
            'reference': line_ref(BANK_LOADER_SCRIPT, "if len(row.get('candidate_doc_ids', ())) < candidate_k"),
            'finding': (
                'load_candidate_bank drops rows missing candidate_doc_ids, labels, '
                'dense_scores, bm25_scores or embeddings.'
            ),
        },
    }
    plan = {
        'schema_version': 1,
        'task': 'q2_stageb_b16_weak_label_repair_smoke_plan',
        'cpu_only': True,
        'started_training': False,
        'input': {
            'input_dir': str(input_dir),
            'weak_pairs_jsonl': str(weak_pairs_path),
            'manifest_json': str(manifest_path),
        },
        'weak_pairs_stats': stats,
        'source_manifest_policy': manifest.get('policy', {}),
        'training_contract': {
            'train_script': str(TRAIN_SCRIPT),
            'bank_loader': str(BANK_LOADER_SCRIPT),
            'mandatory_candidate_root_fields': mandatory_candidate_root_fields,
            'row_pairwise_preference_field': 'old_teacher_pairwise_preferences',
            'row_pairwise_preference_min_schema': {
                'positive_index': 'int, 0 <= value < candidate_k',
                'negative_index': 'int, 0 <= value < candidate_k and != positive_index',
            },
        },
        'code_findings': code_findings,
        'reusable_scripts': reusable_scripts,
        'ready_for_training': ready_for_training,
        'missing_for_direct_training': missing_for_direct_training,
        'needs_corpus_embedding_or_candidate_row_lookup': True,
        'recommended_connection_path': recommended_path,
        'risk_assessment': {
            'direct_training_from_weak_pairs': 'unsafe',
            'candidate_root_augmentation_after_lookup': 'low_to_medium',
            'reason': (
                'The 55 records are useful as pairwise preference intent, but the '
                'training path requires complete row-local candidate roots with '
                'embeddings and score arrays. Directly treating pseudo negatives '
                'as official qrels is explicitly disallowed by the source manifest.'
            ),
        },
    }
    return plan


def markdown_report(plan: dict[str, Any]) -> str:
    stats = plan['weak_pairs_stats']
    training = plan['training_contract']
    missing_items = [
        'weak-pair 输入没有提供 candidate root 的 `candidate_rows.jsonl`。',
        '`weak_pairs.jsonl` 只有 `positive_doc_id`/`negative_doc_id`，没有 row-local `candidate_doc_ids` 数组。',
        '`weak_pairs.jsonl` 没有把正负样本放到 candidate index 上的 `labels` 数组。',
        '`weak_pairs.jsonl` 没有 `load_candidate_bank` 必需的 `dense_scores` 或 `bm25_scores` 数组。',
        '`weak_pairs.jsonl` 没有 `load_candidate_bank` 必需的 query/document embedding 记录。',
        '`weak_pairs.jsonl` 没有 `old_teacher_pairwise_preferences`；必须先把正负 doc id 映射成 row-local index。',
    ]
    missing = '\n'.join(f'- {item}' for item in missing_items)
    reusable_items = [
        (
            '`scripts/research_sae_q2_a2_build_oldpos_injection_root.py`: '
            '可部分复用。它提供了保守注入 candidate row、保留 '
            '`bm25_scores`/`dense_scores`/`embedding_status` 的模式，但当前逻辑面向 old qrel positives 和已有 roots，不是裸 LLM weak pairs。'
        ),
        (
            '`scripts/research_sae_q2_a2_build_oldonly_overlay_root.py`: '
            '可部分复用。它提供 overlay row 和 metadata flag 模式，但明确把 pairwise preferences 留空，单独使用不足以支持 `--loss-row-pairwise-preference`。'
        ),
        (
            '`scripts/research_sae_m330_teacher_v2_rows.py`: '
            '可作为格式参考。它展示了训练实际消费的 `old_teacher_pairwise_preferences` schema：`positive_index`、`negative_index`，以及可选诊断 margin/doc id。'
        ),
        (
            '`scripts/research_sae_mteb_weakshape_candidate_root.py`: '
            '可作为格式参考。它展示了另一个写入兼容 candidate rows 和可选 `old_teacher_pairwise_preferences` 的 builder。'
        ),
    ]
    reusable = '\n'.join(f'- {item}' for item in reusable_items)
    step_items = [
        '确定 StageB B16 要增强的 base train candidate root 和 `candidate_k`。',
        '扫描 `candidate_rows.jsonl`，按 `query_id` 找到候选 row，并在 `candidate_doc_ids` 中定位 `positive_doc_id` 与 `negative_doc_id`。',
        '若正负 doc 同时存在于同一 row，追加 `old_teacher_pairwise_preferences`，字段为 `positive_index` 与 `negative_index`。',
        '若任一 doc 缺失，本 smoke 步骤不要临时合成 embedding；先回查 corpus embeddings/candidate rows，或使用保守注入 builder。',
        'LLM pseudo label 不写入 official qrels，并在产物 manifest 中标记为 weak-label smoke only。',
        '任何 GPU 训练前，先做 CPU preflight 或 `load_candidate_bank` dry-run。',
    ]
    steps = '\n'.join(f'- {item}' for item in step_items)
    return f"""# Q2 StageB B16 weak-label repair smoke 接入计划

## 结论

- `ready_for_training=false`
- 本次没有启动训练；脚本只做 CPU-only 静态检查和报告生成。
- 现有 55 条 `weak_pairs.jsonl` 不能直接作为 `{training['train_script']}` 的 `--train-root`。它们是 pair 意图/LLM pseudo label，不是训练脚本要求的 candidate root。
- 最小安全路径是：从已有完整 candidate root 出发，回查每条 weak pair 的 `query_id`、`positive_doc_id`、`negative_doc_id` 是否能落到同一条 candidate row 的 `candidate_doc_ids` 中，再写入 `old_teacher_pairwise_preferences` 的 row-local index。

## 输入概况

- weak pairs: {stats['row_count']}
- unique queries: {stats['unique_query_ids']}
- unique positive docs: {stats['unique_positive_doc_ids']}
- unique negative docs: {stats['unique_negative_doc_ids']}
- dataset counts: `{json.dumps(stats['dataset_counts'], sort_keys=True, ensure_ascii=False)}`
- compare label counts: `{json.dumps(stats['compare_label_counts'], sort_keys=True, ensure_ascii=False)}`
- pseudo label counts: `{json.dumps(stats['pseudo_label_counts'], sort_keys=True, ensure_ascii=False)}`

## 训练脚本字段契约

`--loss-row-pairwise-preference` 只消费 candidate rows 中已经解析好的 `old_teacher_pairwise_preferences`。最小 pair schema 是：

- `positive_index`: row-local candidate index
- `negative_index`: row-local candidate index

同时 `load_candidate_bank` 还要求完整 candidate root：

- `candidate_rows.jsonl`
- `queries.jsonl` 中每个 query 的 embedding
- `documents.jsonl` 中每个 candidate doc 的 embedding
- candidate row 内 `candidate_doc_ids`、`labels`、`dense_scores`、`bm25_scores` 长度至少为 `candidate_k`
- 每条可训练 row 在 `candidate_k` 内至少有一个 positive label

## 现有 weak_pairs 的缺口

{missing}

## 可复用代码路径

{reusable}

## 推荐最小安全接入路径

{steps}

## 风险判断

- 直接训练：不安全。
- 作为 weak repair preference 增强已有 candidate root：低到中风险，前提是先完成 row-local index 回查、embedding/score 覆盖验证和 CPU preflight。
- source manifest 已声明 `not_official_qrel=true`、`not_safe_judged_negative=true`、`trainable_without_additional_gate=false`，所以不得把这些 pseudo negatives 直接写成官方 qrels。
"""


def main() -> int:
    args = parse_args()
    plan = build_plan(args.input_dir)
    write_json(args.output_json, plan)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown_report(plan), encoding='utf-8')
    print(f'wrote {args.output_json}')
    print(f'wrote {args.output_md}')
    print(f"ready_for_training={str(plan['ready_for_training']).lower()}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
