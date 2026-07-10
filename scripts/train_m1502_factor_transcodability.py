#!/usr/bin/env python3
"""M1502 held-out text-to-factor transcodability gate.

The selected M1501 free factors are frozen.  Small query and document heads
must predict them from canonical PPLX-1024 roots.  Checkpoints are selected by
factor validation loss only; retrieval qrels are used after selection for the
held-out recovery gate.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import torch
from torch import nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1500_sparse_bilinear_teacher_contract import raw_item_id
from audit_m1500_sparse_bilinear_teacher_contract import read_jsonl
from audit_m1501_sparse_bilinear_factorability import baseline_summary
from audit_m1501_sparse_bilinear_factorability import evaluate_penalty
from audit_m1501_sparse_bilinear_factorability import parse_csv
from audit_m1501_sparse_bilinear_factorability import prepare_query_surfaces
from audit_m1501_sparse_bilinear_factorability import topk_rows
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_FACTORS = Path(
    'runs/m1501_sparse_bilinear_factorability_v1/'
    'm1501_selected_factors.npz'
)
DEFAULT_M1501_JSON = Path(
    'runs/m1501_sparse_bilinear_factorability_v1/m1501_factorability.json'
)
DEFAULT_OUTPUT_ROOT = Path('runs/m1502_factor_transcodability_v1')
DEFAULT_ANCHOR_SCHEMA = 'ii42_p1_shared15'


class FactorHead(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int, output_dims: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dims, hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, output_dims),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class DualFactorHead(nn.Module):
    def __init__(self, input_dims: int, hidden_dims: int, output_dims: int):
        super().__init__()
        self.query = FactorHead(input_dims, hidden_dims, output_dims)
        self.document = FactorHead(input_dims, hidden_dims, output_dims)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train the M1502 factor transcodability heads.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--anchor-schema', default=DEFAULT_ANCHOR_SCHEMA)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--factors', type=Path, default=DEFAULT_FACTORS)
    parser.add_argument('--m1501-json', type=Path, default=DEFAULT_M1501_JSON)
    parser.add_argument('--output-root', type=Path,
                        default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--seeds', default='1502,1503,1504')
    parser.add_argument('--hidden-dims', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--weight-decay', type=float, default=1.0e-4)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--clearml', action='store_true')
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected object')
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def parse_key(value: Any) -> tuple[str, str]:
    dataset, item_id = str(value).split('\t', maxsplit=1)
    return dataset, item_id


def load_factors(path: Path) -> dict[str, Any]:
    payload = np.load(path)
    return {
        'document_factors': payload['document_factors'].astype(np.float32),
        'document_keys': [parse_key(value) for value in payload['document_keys']],
        'query_factors': payload['query_factors'].astype(np.float32),
        'query_keys': [parse_key(value) for value in payload['query_keys']],
    }


def load_embedding_map(
    path: Path,
    *,
    dataset: str,
    kind: str,
    needed: set[str] | None = None,
) -> dict[str, np.ndarray]:
    rows = {}
    for row in read_jsonl(path):
        item_id = raw_item_id(row, dataset=dataset, kind=kind)
        if needed is not None and item_id not in needed:
            continue
        embedding = row.get('embedding')
        if not isinstance(embedding, list):
            raise ValueError(f'{path}: row has no embedding: {item_id}')
        vector = np.asarray(embedding, dtype=np.float32)
        if vector.shape != (1024,):
            raise ValueError(
                f'{path}: expected 1024 dimensions for {item_id}, '
                f'got {vector.shape}'
            )
        rows[item_id] = vector
    if needed is not None:
        missing = sorted(needed - set(rows))
        if missing:
            raise ValueError(f'{path}: missing {len(missing)} embeddings')
    return rows


def load_all_embeddings(
    root: Path,
    *,
    query_keys: list[tuple[str, str]],
) -> tuple[
    np.ndarray,
    dict[tuple[str, str], np.ndarray],
    list[tuple[str, str]],
    np.ndarray,
]:
    datasets = sorted({dataset for dataset, _item_id in query_keys})
    query_map = {}
    query_vectors = []
    document_keys = []
    document_vectors = []
    for dataset in datasets:
        needed = {
            query_id
            for query_dataset, query_id in query_keys
            if query_dataset == dataset
        }
        query_rows = load_embedding_map(
            root / dataset / 'queries.p1_atoms.jsonl',
            dataset=dataset,
            kind='q',
            needed=needed,
        )
        for query_id in needed:
            query_map[(dataset, query_id)] = query_rows[query_id]
        doc_rows = load_embedding_map(
            root / dataset / 'documents.p1_atoms.jsonl',
            dataset=dataset,
            kind='d',
        )
        for doc_id in sorted(doc_rows):
            document_keys.append((dataset, doc_id))
            document_vectors.append(doc_rows[doc_id])
    for key in query_keys:
        query_vectors.append(query_map[key])
    return (
        np.stack(query_vectors),
        query_map,
        document_keys,
        np.stack(document_vectors),
    )


def stratified_split(
    keys: list[tuple[str, str]],
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, (dataset, _item_id) in enumerate(keys):
        groups[dataset].append(index)
    rng = np.random.default_rng(seed)
    train = []
    validation = []
    test = []
    for indices in groups.values():
        values = np.asarray(indices, dtype=np.int64)
        rng.shuffle(values)
        count = len(values)
        if count >= 6:
            test_count = max(1, int(round(0.15 * count)))
            validation_count = max(1, int(round(0.15 * count)))
        elif count >= 3:
            test_count = 1
            validation_count = 1
        else:
            test_count = 0
            validation_count = 0
        test.extend(values[:test_count].tolist())
        validation.extend(
            values[test_count:test_count + validation_count].tolist()
        )
        train.extend(values[test_count + validation_count:].tolist())
    return {
        'test': np.asarray(sorted(test), dtype=np.int64),
        'train': np.asarray(sorted(train), dtype=np.int64),
        'validation': np.asarray(sorted(validation), dtype=np.int64),
    }


def factor_scale(target: np.ndarray, indices: np.ndarray) -> float:
    values = target[indices]
    active = np.abs(values) > 1.0e-15
    if not np.any(active):
        return 1.0
    return max(float(np.sqrt(np.mean(values[active] ** 2))), 1.0e-8)


def balanced_factor_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    squared = (predicted - target) ** 2
    active = torch.abs(target) > 1.0e-8
    inactive = ~active
    active_loss = (
        squared[active].mean() if torch.any(active)
        else torch.zeros((), device=predicted.device)
    )
    inactive_loss = (
        squared[inactive].mean() if torch.any(inactive)
        else torch.zeros((), device=predicted.device)
    )
    return active_loss + inactive_loss


def resolve_device(name: str) -> torch.device:
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def batches(indices: np.ndarray, batch_size: int) -> list[np.ndarray]:
    return [
        indices[offset:offset + batch_size]
        for offset in range(0, len(indices), batch_size)
    ]


def tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def index_tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.long, device=device)


def validation_loss(
    model: DualFactorHead,
    *,
    document_inputs: torch.Tensor,
    document_targets: torch.Tensor,
    document_validation: np.ndarray,
    query_inputs: torch.Tensor,
    query_targets: torch.Tensor,
    query_validation: np.ndarray,
) -> float:
    model.eval()
    with torch.no_grad():
        q_indices = index_tensor(query_validation, query_inputs.device)
        d_indices = index_tensor(document_validation, document_inputs.device)
        query_loss = balanced_factor_loss(
            model.query(query_inputs[q_indices]),
            query_targets[q_indices],
        )
        document_loss = balanced_factor_loss(
            model.document(document_inputs[d_indices]),
            document_targets[d_indices],
        )
    return float((query_loss + document_loss).cpu())


def train_seed(
    *,
    args: argparse.Namespace,
    document_inputs: np.ndarray,
    document_split: dict[str, np.ndarray],
    document_targets: np.ndarray,
    query_inputs: np.ndarray,
    query_split: dict[str, np.ndarray],
    query_targets: np.ndarray,
    seed: int,
) -> tuple[DualFactorHead, dict[str, Any], float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(args.device)
    query_scale = factor_scale(query_targets, query_split['train'])
    document_scale = factor_scale(document_targets, document_split['train'])
    q_inputs = tensor(query_inputs, device)
    d_inputs = tensor(document_inputs, device)
    q_targets = tensor(query_targets / query_scale, device)
    d_targets = tensor(document_targets / document_scale, device)
    model = DualFactorHead(
        input_dims=query_inputs.shape[1],
        hidden_dims=args.hidden_dims,
        output_dims=query_targets.shape[1],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    epoch0 = validation_loss(
        model,
        document_inputs=d_inputs,
        document_targets=d_targets,
        document_validation=document_split['validation'],
        query_inputs=q_inputs,
        query_targets=q_targets,
        query_validation=query_split['validation'],
    )
    best_loss = epoch0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history = [{'epoch': 0, 'validation_loss': epoch0}]
    stale = 0
    rng = np.random.default_rng(seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        q_order = query_split['train'].copy()
        d_order = document_split['train'].copy()
        rng.shuffle(q_order)
        rng.shuffle(d_order)
        q_batches = batches(q_order, min(args.batch_size, len(q_order)))
        d_batches = batches(d_order, args.batch_size)
        step_count = max(len(q_batches), len(d_batches))
        for step in range(step_count):
            q_batch = index_tensor(
                q_batches[step % len(q_batches)],
                device,
            )
            d_batch = index_tensor(
                d_batches[step % len(d_batches)],
                device,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = balanced_factor_loss(
                model.query(q_inputs[q_batch]),
                q_targets[q_batch],
            ) + balanced_factor_loss(
                model.document(d_inputs[d_batch]),
                d_targets[d_batch],
            )
            loss.backward()
            optimizer.step()
        current = validation_loss(
            model,
            document_inputs=d_inputs,
            document_targets=d_targets,
            document_validation=document_split['validation'],
            query_inputs=q_inputs,
            query_targets=q_targets,
            query_validation=query_split['validation'],
        )
        history.append({'epoch': epoch, 'validation_loss': current})
        if current < best_loss - 1.0e-6:
            best_loss = current
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    model = model.to('cpu')
    metadata = {
        'best_epoch': best_epoch,
        'best_validation_loss': best_loss,
        'device': str(device),
        'epoch0_validation_loss': epoch0,
        'history': history,
        'trained_epoch_count': len(history) - 1,
    }
    return model, metadata, query_scale, document_scale


def predict(
    head: FactorHead,
    values: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    scale: float,
) -> np.ndarray:
    head = head.to(device)
    head.eval()
    rows = []
    with torch.no_grad():
        for offset in range(0, len(values), batch_size):
            batch = tensor(values[offset:offset + batch_size], device)
            rows.append(head(batch).cpu().numpy())
    head.to('cpu')
    return np.concatenate(rows, axis=0).astype(np.float64) * scale


def cosine_mean(predicted: np.ndarray, target: np.ndarray) -> float:
    values = []
    for left, right in zip(predicted, target, strict=True):
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator > 1.0e-12:
            values.append(float(np.dot(left, right)) / denominator)
    return sum(values) / len(values) if values else 0.0


def support_metrics(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    topk: int,
) -> dict[str, float]:
    predicted_sparse = topk_rows(predicted, topk)
    precisions = []
    recalls = []
    for left, right in zip(predicted_sparse, target, strict=True):
        predicted_set = set(np.flatnonzero(np.abs(left) > 1.0e-15))
        target_set = set(np.flatnonzero(np.abs(right) > 1.0e-15))
        if not target_set:
            recalls.append(float(not predicted_set))
            continue
        overlap = len(predicted_set & target_set)
        precisions.append(overlap / max(len(predicted_set), 1))
        recalls.append(overlap / len(target_set))
    return {
        'cosine': cosine_mean(predicted_sparse, target),
        'support_precision': sum(precisions) / len(precisions)
        if precisions else 0.0,
        'support_recall': sum(recalls) / len(recalls) if recalls else 0.0,
    }


def retrieval_recovery(
    *,
    all_document_factors: np.ndarray,
    all_document_keys: list[tuple[str, str]],
    all_query_factors: np.ndarray,
    baseline: dict[str, Any],
    candidate_k: int,
    free_document_factors: np.ndarray,
    free_document_keys: list[tuple[str, str]],
    free_query_factors: np.ndarray,
    lambda_value: float,
    query_keys: list[tuple[str, str]],
    query_surfaces: dict[tuple[str, str], Any],
    surfaces: dict[str, Any],
    test_indices: np.ndarray,
) -> dict[str, Any]:
    test_keys = [query_keys[index] for index in test_indices]
    free_query = free_query_factors[test_indices]
    predicted_query = all_query_factors[test_indices]

    free_penalty = free_query @ free_document_factors.T
    free_touched = (
        (np.abs(free_query) > 1.0e-15).astype(np.int8)
        @ (np.abs(free_document_factors) > 1.0e-15).astype(np.int8).T
    ) > 0
    free_result = evaluate_penalty(
        free_penalty,
        free_touched,
        baseline=baseline,
        candidate_k=candidate_k,
        docs=free_document_keys,
        lambdas=[lambda_value],
        query_keys=test_keys,
        query_surfaces=query_surfaces,
        surfaces=surfaces,
    )['selected']

    predicted_penalty = predicted_query @ all_document_factors.T
    predicted_touched = (
        (np.abs(predicted_query) > 1.0e-15).astype(np.int8)
        @ (np.abs(all_document_factors) > 1.0e-15).astype(np.int8).T
    ) > 0
    predicted_result = evaluate_penalty(
        predicted_penalty,
        predicted_touched,
        baseline=baseline,
        candidate_k=candidate_k,
        docs=all_document_keys,
        lambdas=[lambda_value],
        query_keys=test_keys,
        query_surfaces=query_surfaces,
        surfaces=surfaces,
    )['selected']
    free_gain = float(free_result['utility_delta'])
    predicted_gain = float(predicted_result['utility_delta'])
    recovery = predicted_gain / free_gain if free_gain > 0.0 else 0.0
    return {
        'free_factor': free_result,
        'predicted': predicted_result,
        'recovery': recovery,
        'test_query_count': len(test_keys),
    }


def checkpoint_payload(
    model: DualFactorHead,
    *,
    args: argparse.Namespace,
    document_scale: float,
    metadata: dict[str, Any],
    query_scale: float,
    seed: int,
) -> dict[str, Any]:
    return {
        'config': {
            'hidden_dims': args.hidden_dims,
            'input_dims': 1024,
            'output_dims': 16,
            'topk': 4,
        },
        'document_scale': document_scale,
        'metadata': metadata,
        'query_scale': query_scale,
        'seed': seed,
        'state_dict': model.state_dict(),
    }


def gate_for_seeds(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    recoveries = [float(row['retrieval']['recovery']) for row in seed_rows]
    non_epoch0 = all(int(row['training']['best_epoch']) > 0 for row in seed_rows)
    positive_count = sum(
        float(row['retrieval']['predicted']['utility_delta']) > 0.0
        for row in seed_rows
    )
    mean_recovery = sum(recoveries) / len(recoveries) if recoveries else 0.0
    checks = {
        'mean_recovery_at_least_70pct': mean_recovery >= 0.70,
        'non_epoch0_all_seeds': non_epoch0,
        'positive_at_least_two_seeds': positive_count >= 2,
    }
    return {
        'checks': checks,
        'decision': 'proceed_to_m1503' if all(checks.values())
        else 'stop_before_m1503',
        'mean_recovery': mean_recovery,
        'passed': all(checks.values()),
        'positive_seed_count': positive_count,
    }


def maybe_clearml(args: argparse.Namespace) -> Any:
    if not args.clearml:
        return None
    try:
        from clearml import Task

        Task.set_credentials(
            api_host='http://100.116.110.26:8008',
            files_host='http://100.116.110.26:8081',
            web_host='http://100.116.110.26:8080',
        )
        return Task.init(
            project_name='II-42',
            task_name='M1502 factor transcodability',
            reuse_last_task_id=False,
        )
    except Exception as exc:  # Tracking must not invalidate the experiment.
        print(f'[m1502] ClearML unavailable: {exc}', file=sys.stderr)
        return None


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1502 Factor Transcodability',
        '',
        f'- Decision: `{payload["gate"]["decision"]}`',
        f'- Mean free-factor gain recovery: '
        f'`{payload["gate"]["mean_recovery"]:.4f}`',
        f'- Positive seeds: `{payload["gate"]["positive_seed_count"]}` / '
        f'`{len(payload["seeds"])}`',
        '',
        '| Seed | BestEpoch | Epoch0Loss | BestLoss | QCos | QSupportR | DCos | DSupportR | FreeUtility | PredUtility | Recovery |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['seeds']:
        lines.append(
            f'| {row["seed"]} | {row["training"]["best_epoch"]} | '
            f'{row["training"]["epoch0_validation_loss"]:.6f} | '
            f'{row["training"]["best_validation_loss"]:.6f} | '
            f'{row["query_test"]["cosine"]:.4f} | '
            f'{row["query_test"]["support_recall"]:.4f} | '
            f'{row["document_test"]["cosine"]:.4f} | '
            f'{row["document_test"]["support_recall"]:.4f} | '
            f'{row["retrieval"]["free_factor"]["utility_delta"]:+.6f} | '
            f'{row["retrieval"]["predicted"]["utility_delta"]:+.6f} | '
            f'{row["retrieval"]["recovery"]:.4f} |'
        )
    lines.extend([
        '',
        'The checkpoint is selected only from held-out factor loss. Retrieval',
        'metrics are computed after selection with the frozen M1501 lambda.',
        'The gate requires mean recovery at least 70%, all best checkpoints',
        'after epoch 0, and positive predicted utility in at least two seeds.',
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    task = maybe_clearml(args)
    factors = load_factors(args.factors)
    m1501 = read_json(args.m1501_json)
    selected = m1501['gate']['selected']
    if int(selected['rank']) != 16 or int(selected['topk']) != 4:
        raise ValueError('M1502 requires the frozen rank16/topk4 factors')
    lambda_value = float(selected['lambda'])
    query_keys = factors['query_keys']
    query_embeddings, _query_map, all_doc_keys, all_doc_embeddings = (
        load_all_embeddings(
            args.query_atoms_root,
            query_keys=query_keys,
        )
    )
    all_doc_index = {key: index for index, key in enumerate(all_doc_keys)}
    target_doc_inputs = np.stack([
        all_doc_embeddings[all_doc_index[key]]
        for key in factors['document_keys']
    ])

    with psycopg.connect(args.dsn) as conn:
        surfaces, query_surfaces = prepare_query_surfaces(
            conn,
            args=args,
            query_keys=query_keys,
        )
    seeds = [int(value) for value in parse_csv(args.seeds)]
    seed_rows = []
    args.output_root.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        query_split = stratified_split(query_keys, seed=seed)
        document_split = stratified_split(
            factors['document_keys'],
            seed=seed + 10000,
        )
        model, training, query_scale, document_scale = train_seed(
            args=args,
            document_inputs=target_doc_inputs,
            document_split=document_split,
            document_targets=factors['document_factors'],
            query_inputs=query_embeddings,
            query_split=query_split,
            query_targets=factors['query_factors'],
            seed=seed,
        )
        inference_device = resolve_device(args.device)
        predicted_queries = topk_rows(
            predict(
                model.query,
                query_embeddings,
                batch_size=args.batch_size,
                device=inference_device,
                scale=query_scale,
            ),
            4,
        )
        predicted_docs = topk_rows(
            predict(
                model.document,
                all_doc_embeddings,
                batch_size=args.batch_size,
                device=inference_device,
                scale=document_scale,
            ),
            4,
        )
        predicted_target_docs = np.stack([
            predicted_docs[all_doc_index[key]]
            for key in factors['document_keys']
        ])
        query_test = support_metrics(
            predicted_queries[query_split['test']],
            factors['query_factors'][query_split['test']],
            topk=4,
        )
        document_test = support_metrics(
            predicted_target_docs[document_split['test']],
            factors['document_factors'][document_split['test']],
            topk=4,
        )
        test_keys = [query_keys[index] for index in query_split['test']]
        baseline = baseline_summary(
            candidate_k=args.candidate_k,
            query_keys=test_keys,
            query_surfaces=query_surfaces,
        )
        retrieval = retrieval_recovery(
            all_document_factors=predicted_docs,
            all_document_keys=all_doc_keys,
            all_query_factors=predicted_queries,
            baseline=baseline,
            candidate_k=args.candidate_k,
            free_document_factors=factors['document_factors'],
            free_document_keys=factors['document_keys'],
            free_query_factors=factors['query_factors'],
            lambda_value=lambda_value,
            query_keys=query_keys,
            query_surfaces=query_surfaces,
            surfaces=surfaces,
            test_indices=query_split['test'],
        )
        checkpoint = args.output_root / f'm1502_seed{seed}.pt'
        torch.save(
            checkpoint_payload(
                model,
                args=args,
                document_scale=document_scale,
                metadata=training,
                query_scale=query_scale,
                seed=seed,
            ),
            checkpoint,
        )
        seed_rows.append({
            'checkpoint': str(checkpoint),
            'document_split': {
                key: len(value) for key, value in document_split.items()
            },
            'document_test': document_test,
            'query_split': {
                key: len(value) for key, value in query_split.items()
            },
            'query_test': query_test,
            'retrieval': retrieval,
            'seed': seed,
            'training': training,
        })
        if task is not None:
            logger = task.get_logger()
            logger.report_scalar(
                'recovery',
                'heldout',
                iteration=seed,
                value=float(retrieval['recovery']),
            )
    gate = gate_for_seeds(seed_rows)
    output_json = args.output_root / 'm1502_factor_transcodability.json'
    output_md = args.output_root / 'm1502_factor_transcodability.md'
    payload = {
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'factor_artifact': str(args.factors),
        'gate': gate,
        'lambda': lambda_value,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'schema': 'm1502_factor_transcodability_v1',
        'seeds': seed_rows,
        'surface': {
            'all_document_count': len(all_doc_keys),
            'factor_document_count': len(factors['document_keys']),
            'query_count': len(query_keys),
        },
    }
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    if task is not None:
        task.get_logger().report_text(json.dumps(gate, sort_keys=True))
        task.close()
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'decision': payload['gate']['decision'],
        'mean_recovery': payload['gate']['mean_recovery'],
        'output': payload['outputs']['json'],
    }, sort_keys=True))


if __name__ == '__main__':
    main()
