#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_common import write_json  # noqa: E402
from research_sae_m110_full_corpus_index_eval import (  # noqa: E402
    average_metrics,
    clip_sparse_vectors,
    load_embeddings,
    load_queries,
    load_retriever,
    ranking_metrics,
    read_jsonl,
    sparse_df_counter,
)
from research_sae_m150_top100_root_cause import (  # noqa: E402
    load_baseline_rankings,
    load_qrels,
    mean,
    minmax_score_fusion,
    recall_at,
    sample_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Probe C8 sparse score calibration policies over an existing '
            'SAE top-k candidate pool.'
        ),
    )
    parser.add_argument('--corpus-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baseline-rankings', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--final-k', type=int, default=100)
    parser.add_argument('--doc-batch-size', type=int, default=2048)
    parser.add_argument('--query-batch-size', type=int, default=64)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-queries', type=int, default=2000)
    parser.add_argument('--query-sample-seed', type=int, default=1507)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--linear-epochs', type=int, default=160)
    parser.add_argument('--linear-lr', type=float, default=0.05)
    parser.add_argument('--mlp-epochs', type=int, default=80)
    parser.add_argument('--mlp-hidden', type=int, default=32)
    parser.add_argument('--mlp-lr', type=float, default=0.002)
    parser.add_argument('--mlp-pairwise-weight', type=float, default=0.5)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m150_c8_scorer] {message}', flush=True)


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(
            vector.indices.detach().cpu().tolist(),
            vector.values.detach().cpu().tolist(),
        )
    }


def minmax_map(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if abs(hi - lo) < 1.0e-8:
        return {key: 1.0 for key in values}
    return {
        key: (value - lo) / (hi - lo)
        for key, value in values.items()
    }


def sorted_top(scores: dict[str, float], top_k: int) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]


def evaluate(
    rankings: dict[str, list[str]],
    relevant_by_query: dict[str, set[str]],
) -> dict[str, float]:
    rows = [
        ranking_metrics(rankings[query_id], relevant, ks=(10, 20, 100))
        for query_id, relevant in relevant_by_query.items()
    ]
    return average_metrics(rows)


def evaluate_split(
    rankings: dict[str, list[str]],
    relevant_by_query: dict[str, set[str]],
    split_by_query: dict[str, str],
    split: str,
) -> dict[str, float]:
    rows = [
        ranking_metrics(rankings[query_id], relevant, ks=(10, 20, 100))
        for query_id, relevant in relevant_by_query.items()
        if split_by_query[query_id] == split
    ]
    return average_metrics(rows)


def train_linear_ranker(
    query_rows: list[dict[str, Any]],
    *,
    epochs: int,
    lr: float,
) -> dict[str, Any]:
    train_features = []
    train_labels = []
    for row in query_rows:
        if row['split'] != 'train':
            continue
        labels = torch.tensor(row['labels'], dtype=torch.float32)
        if labels.sum().item() <= 0:
            continue
        train_features.append(torch.tensor(row['features'], dtype=torch.float32))
        train_labels.append(labels)
    if not train_features:
        return {'rankings': {}, 'summary': {'trained': False}}

    x_train = torch.cat(train_features, dim=0)
    y_train = torch.cat(train_labels, dim=0)
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True).clamp_min(1.0e-6)
    x_train = (x_train - mean) / std
    positives = y_train.sum().clamp_min(1.0)
    negatives = (y_train.numel() - positives).clamp_min(1.0)
    pos_weight = torch.tensor([min(200.0, float(negatives / positives))])

    model = torch.nn.Linear(x_train.shape[-1], 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train).squeeze(-1)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()

    rankings = {}
    with torch.no_grad():
        for row in query_rows:
            x = torch.tensor(row['features'], dtype=torch.float32)
            x = (x - mean) / std
            scores = model(x).squeeze(-1).tolist()
            ranked = sorted(
                zip(row['doc_ids'], scores),
                key=lambda item: item[1],
                reverse=True,
            )
            rankings[row['query_id']] = [doc_id for doc_id, _score in ranked[:100]]
    return {
        'rankings': rankings,
        'summary': {
            'bias': float(model.bias.detach().reshape(-1)[0]),
            'feature_mean': mean.reshape(-1).tolist(),
            'feature_std': std.reshape(-1).tolist(),
            'trained': True,
            'weights': model.weight.detach().reshape(-1).tolist(),
        },
    }


class CandidateRankerMLP(torch.nn.Module):
    def __init__(self, *, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _normalized_query_tensor(
    row: dict[str, Any],
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.tensor(row['features'], dtype=torch.float32, device=device)
    labels = torch.tensor(row['labels'], dtype=torch.float32, device=device)
    return (features - mean) / std, labels


def train_mlp_ranker(
    query_rows: list[dict[str, Any]],
    *,
    device: torch.device,
    epochs: int,
    hidden_dim: int,
    lr: float,
    pairwise_weight: float,
) -> dict[str, Any]:
    train_rows = [
        row for row in query_rows
        if row['split'] == 'train' and sum(row['labels']) > 0
    ]
    if not train_rows:
        return {'rankings': {}, 'summary': {'trained': False}}

    train_features = torch.cat([
        torch.tensor(row['features'], dtype=torch.float32)
        for row in train_rows
    ], dim=0)
    mean = train_features.mean(dim=0, keepdim=True).to(device)
    std = train_features.std(dim=0, keepdim=True).clamp_min(1.0e-6).to(device)
    model = CandidateRankerMLP(
        input_dim=train_features.shape[-1],
        hidden_dim=hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-3)

    generator = torch.Generator()
    generator.manual_seed(15083)
    for _epoch in range(epochs):
        order = torch.randperm(len(train_rows), generator=generator).tolist()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for row_index in order:
            features, labels = _normalized_query_tensor(
                train_rows[row_index],
                mean=mean,
                std=std,
                device=device,
            )
            logits = model(features)
            positives = labels > 0.0
            if positives.sum().item() <= 0:
                continue
            positive_logits = logits.masked_fill(~positives, -1.0e9)
            ce_loss = -(
                torch.logsumexp(positive_logits, dim=0)
                - torch.logsumexp(logits, dim=0)
            )
            negative_logits = logits.masked_fill(positives, -1.0e9)
            pair_loss = F.softplus(
                torch.logsumexp(negative_logits, dim=0)
                - torch.logsumexp(positive_logits, dim=0),
            )
            losses.append(ce_loss + pairwise_weight * pair_loss)
            if len(losses) >= 16:
                loss = torch.stack(losses).mean()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                losses.clear()
        if losses:
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()

    rankings = {}
    model.eval()
    with torch.no_grad():
        for row in query_rows:
            features, _labels = _normalized_query_tensor(
                row,
                mean=mean,
                std=std,
                device=device,
            )
            scores = model(features).detach().cpu().tolist()
            ranked = sorted(
                zip(row['doc_ids'], scores),
                key=lambda item: item[1],
                reverse=True,
            )
            rankings[row['query_id']] = [doc_id for doc_id, _score in ranked[:100]]
    return {
        'rankings': rankings,
        'summary': {
            'hidden_dim': hidden_dim,
            'trained': True,
        },
    }


def split_queries(query_ids: Sequence[str]) -> dict[str, str]:
    offsets = sample_indices(query_ids, max_queries=len(query_ids), seed=8719)
    train_cut = len(offsets) // 2
    train = {query_ids[index] for index in offsets[:train_cut]}
    return {
        query_id: 'train' if query_id in train else 'eval'
        for query_id in query_ids
    }


def score_candidate(
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
    atom_idf: dict[int, float],
    atom_sqrt_idf: dict[int, float],
    atom_low_df: dict[int, float],
) -> dict[str, float]:
    raw = 0.0
    idf = 0.0
    sqrt_idf = 0.0
    low_df = 0.0
    high_df = 0.0
    shared = 0
    for atom, q_value in query_atoms.items():
        doc_value = doc_atoms.get(atom)
        if doc_value is None:
            continue
        contribution = q_value * doc_value
        raw += contribution
        idf += contribution * atom_idf.get(atom, 1.0)
        sqrt_idf += contribution * atom_sqrt_idf.get(atom, 1.0)
        low_df += contribution * atom_low_df.get(atom, 1.0)
        high_df += contribution * (1.0 - atom_low_df.get(atom, 1.0))
        shared += 1
    return {
        'high_df': high_df,
        'idf': idf,
        'low_df': low_df,
        'raw': raw,
        'shared': float(shared),
        'sqrt_idf': sqrt_idf,
    }


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M150 C8 Sparse Scorer Probe',
        '',
        'This probe reranks SAE top-k candidates with atom-DF-aware sparse '
        'score variants. It does not retrain the encoder.',
        '',
        '## Best Eval Policies',
        '',
        '| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, metrics in payload['best_eval_policies']:
        lines.append(
            f"| `{name}` | {metrics.get('recall@100', 0.0):.4f} | "
            f"{metrics.get('mrr@20', 0.0):.4f} | "
            f"{metrics.get('ndcg@10', 0.0):.4f} | "
            f"{metrics.get('map@100', 0.0):.4f} |",
        )

    lines.extend(['', '## Baselines', ''])
    lines.extend([
        '| Source | Split | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ])
    for source, split_rows in payload['baseline_metrics'].items():
        for split, metrics in split_rows.items():
            lines.append(
                f"| `{source}` | `{split}` | "
                f"{metrics.get('recall@100', 0.0):.4f} | "
                f"{metrics.get('mrr@20', 0.0):.4f} | "
                f"{metrics.get('ndcg@10', 0.0):.4f} | "
                f"{metrics.get('map@100', 0.0):.4f} |",
            )

    lines.extend(['', '## Interpretation', ''])
    lines.extend(payload['interpretation'])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    log(f'loading qrels from {args.corpus_root}')
    qrels = load_qrels(args.corpus_root)
    log('reading documents')
    doc_rows = read_jsonl(args.corpus_root / 'documents.jsonl')
    log('reading queries')
    query_rows = read_jsonl(args.corpus_root / 'queries.jsonl')
    log('loading document embeddings')
    doc_ids, _doc_texts, doc_embeddings = load_embeddings(doc_rows)
    log('loading query embeddings')
    query_ids, _query_texts, query_embeddings, relevant = load_queries(
        query_rows,
        qrels,
    )

    embed_doc_set = set(doc_ids)
    valid = [
        index for index, rel in enumerate(relevant)
        if rel & embed_doc_set
    ]
    sampled_valid_offsets = sample_indices(
        [query_ids[index] for index in valid],
        max_queries=args.max_queries,
        seed=args.query_sample_seed,
    )
    valid = [valid[index] for index in sampled_valid_offsets]
    query_ids = [query_ids[index] for index in valid]
    query_embeddings = query_embeddings[valid]
    relevant = [relevant[index] & embed_doc_set for index in valid]
    relevant_by_query = dict(zip(query_ids, relevant))
    split_by_query = split_queries(query_ids)

    from diffsae import SparseDotConfig
    from diffsae.index import SparseInvertedIndex, encode_sparse_vectors

    log(f'loading checkpoint {args.checkpoint}')
    retriever = load_retriever(args.checkpoint, device=device)
    scoring = SparseDotConfig(normalize=True, score_scale=20.0)

    log('encoding document sparse vectors')
    doc_vectors = encode_sparse_vectors(
        retriever.query_sae,
        doc_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.doc_batch_size,
        device=device,
    )
    if args.doc_active_k > 0:
        doc_vectors = clip_sparse_vectors(doc_vectors, active_k=args.doc_active_k)

    log('building atom weights')
    df_counts = sparse_df_counter(doc_vectors)
    doc_count = max(1, len(doc_vectors))
    atom_idf = {
        atom: torch.log(torch.tensor((doc_count + 1.0) / (count + 1.0))).item()
        for atom, count in df_counts.items()
    }
    max_idf = max(atom_idf.values()) if atom_idf else 1.0
    atom_idf = {
        atom: value / max_idf
        for atom, value in atom_idf.items()
    }
    atom_sqrt_idf = {
        atom: value ** 0.5
        for atom, value in atom_idf.items()
    }
    atom_low_df = {
        atom: 1.0 / (1.0 + 25.0 * (df_counts.get(atom, 0) / doc_count))
        for atom in df_counts
    }
    allowed_query_atoms = None
    if args.max_df_ratio < 1.0:
        max_df = int(args.max_df_ratio * doc_count)
        allowed_query_atoms = {
            atom for atom, count in df_counts.items()
            if count <= max_df
        }

    log('building sparse index')
    sparse_index = SparseInvertedIndex.from_sparse_vectors(
        doc_vectors,
        scoring=scoring,
        doc_ids=doc_ids,
    )
    doc_vector_by_id = dict(zip(doc_ids, doc_vectors))
    doc_atom_cache: dict[str, dict[int, float]] = {}

    log('encoding query sparse vectors')
    query_vectors = encode_sparse_vectors(
        retriever.query_sae,
        query_embeddings,
        scoring=scoring,
        mode='hard',
        batch_size=args.query_batch_size,
        device=device,
    )
    if args.query_active_k > 0:
        query_vectors = clip_sparse_vectors(
            query_vectors,
            active_k=args.query_active_k,
            allowed=allowed_query_atoms,
        )

    baselines = load_baseline_rankings(args.baseline_rankings)
    policies: dict[str, dict[str, list[str]]] = defaultdict(dict)
    linear_rows: list[dict[str, Any]] = []
    linear_feature_names = (
        'sae_score',
        'idf',
        'sqrt_idf',
        'low_df',
        'shared',
        'bm25_norm',
        'bm25_rank',
        'sae_rank',
        'has_bm25',
    )

    log(f'searching SAE top{args.top_k} and reranking candidates')
    for offset, (query_id, vector) in enumerate(
        zip(query_ids, query_vectors),
        start=1,
    ):
        if offset % 100 == 0:
            log(f'queries={offset}/{len(query_ids)}')
        result = sparse_index.search_with_stats(vector, top_k=args.top_k)
        sae_scored = [(str(row.doc_id), float(row.score)) for row in result.results]
        bm25_scored = baselines.get(query_id, {}).get('bm25', [])
        relevant_docs = relevant_by_query[query_id]
        query_atoms = sparse_to_dict(vector)

        candidate_features: dict[str, dict[str, float]] = {}
        for doc_id, raw_score in sae_scored:
            doc_atoms = doc_atom_cache.get(doc_id)
            if doc_atoms is None:
                doc_atoms = sparse_to_dict(doc_vector_by_id[doc_id])
                doc_atom_cache[doc_id] = doc_atoms
            features = score_candidate(
                query_atoms,
                doc_atoms,
                atom_idf,
                atom_sqrt_idf,
                atom_low_df,
            )
            features['sae_score'] = raw_score
            candidate_features[doc_id] = features

        feature_names = ('sae_score', 'idf', 'sqrt_idf', 'low_df', 'shared')
        normalized_by_feature = {
            feature: minmax_map({
                doc_id: features[feature]
                for doc_id, features in candidate_features.items()
            })
            for feature in feature_names
        }
        for feature in feature_names:
            policies[f'sae_{feature}_rerank'][query_id] = [
                doc_id for doc_id, _score in sorted_top(
                    normalized_by_feature[feature],
                    args.final_k,
                )
            ]

        bm25_norm = minmax_map(dict(bm25_scored[:100]))
        bm25_rank = {
            doc_id: 1.0 / math.log2(rank + 1.0)
            for rank, (doc_id, _score) in enumerate(bm25_scored[:100], start=1)
        }
        sae_rank = {
            doc_id: 1.0 / math.log2(rank + 1.0)
            for rank, (doc_id, _score) in enumerate(sae_scored, start=1)
        }
        candidate_ids = sorted(set(candidate_features) | set(bm25_norm))
        linear_features = []
        linear_labels = []
        for doc_id in candidate_ids:
            linear_features.append([
                normalized_by_feature['sae_score'].get(doc_id, 0.0),
                normalized_by_feature['idf'].get(doc_id, 0.0),
                normalized_by_feature['sqrt_idf'].get(doc_id, 0.0),
                normalized_by_feature['low_df'].get(doc_id, 0.0),
                normalized_by_feature['shared'].get(doc_id, 0.0),
                bm25_norm.get(doc_id, 0.0),
                bm25_rank.get(doc_id, 0.0),
                sae_rank.get(doc_id, 0.0),
                1.0 if doc_id in bm25_norm else 0.0,
            ])
            linear_labels.append(1.0 if doc_id in relevant_docs else 0.0)
        linear_rows.append({
            'doc_ids': candidate_ids,
            'features': linear_features,
            'labels': linear_labels,
            'query_id': query_id,
            'split': split_by_query[query_id],
        })

        blend_specs = {
            'blend_raw_idf_70_30': {'sae_score': 0.7, 'idf': 0.3},
            'blend_raw_idf_50_50': {'sae_score': 0.5, 'idf': 0.5},
            'blend_raw_lowdf_70_30': {'sae_score': 0.7, 'low_df': 0.3},
            'blend_idf_lowdf_50_50': {'idf': 0.5, 'low_df': 0.5},
        }
        for name, weights in blend_specs.items():
            scores: dict[str, float] = defaultdict(float)
            for feature, weight in weights.items():
                for doc_id, score in normalized_by_feature[feature].items():
                    scores[doc_id] += weight * score
            policies[name][query_id] = [
                doc_id for doc_id, _score in sorted_top(scores, args.final_k)
            ]

        for window in (100, 200, 500, 1000):
            base_sae = sae_scored[:window]
            for feature in ('sae_score', 'idf', 'low_df'):
                feature_scored = [
                    (doc_id, candidate_features[doc_id][feature])
                    for doc_id, _score in base_sae
                ]
                fused = minmax_score_fusion(
                    feature_scored,
                    bm25_scored[:100],
                    weight_a=1.32,
                    weight_b=0.76,
                    top_k=args.final_k,
                )
                policies[f'bm25_{feature}_win{window}'][query_id] = [
                    doc_id for doc_id, _score in fused
                ]

    baseline_rankings: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for query_id in query_ids:
        for source in ('bm25', 'dense', 'bm25_sae_score_fusion', 'sae'):
            baseline_rankings[source][query_id] = [
                doc_id
                for doc_id, _score in baselines.get(query_id, {}).get(source, [])
            ]

    baseline_metrics = {}
    for source, rankings in baseline_rankings.items():
        baseline_metrics[source] = {
            'all': evaluate(rankings, relevant_by_query),
            'eval': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'eval',
            ),
            'train': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'train',
            ),
        }

    policy_metrics = {}
    for name, rankings in policies.items():
        policy_metrics[name] = {
            'all': evaluate(rankings, relevant_by_query),
            'eval': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'eval',
            ),
            'train': evaluate_split(
                rankings,
                relevant_by_query,
                split_by_query,
                'train',
            ),
        }

    log('training linear top100 candidate ranker')
    linear_probe = train_linear_ranker(
        linear_rows,
        epochs=args.linear_epochs,
        lr=args.linear_lr,
    )
    if linear_probe['summary'].get('trained'):
        policies['linear_candidate_ranker'] = linear_probe['rankings']
        policy_metrics['linear_candidate_ranker'] = {
            'all': evaluate(linear_probe['rankings'], relevant_by_query),
            'eval': evaluate_split(
                linear_probe['rankings'],
                relevant_by_query,
                split_by_query,
                'eval',
            ),
            'train': evaluate_split(
                linear_probe['rankings'],
                relevant_by_query,
                split_by_query,
                'train',
            ),
        }

    log('training MLP top100 candidate ranker')
    mlp_probe = train_mlp_ranker(
        linear_rows,
        device=device,
        epochs=args.mlp_epochs,
        hidden_dim=args.mlp_hidden,
        lr=args.mlp_lr,
        pairwise_weight=args.mlp_pairwise_weight,
    )
    if mlp_probe['summary'].get('trained'):
        policies['mlp_candidate_ranker'] = mlp_probe['rankings']
        policy_metrics['mlp_candidate_ranker'] = {
            'all': evaluate(mlp_probe['rankings'], relevant_by_query),
            'eval': evaluate_split(
                mlp_probe['rankings'],
                relevant_by_query,
                split_by_query,
                'eval',
            ),
            'train': evaluate_split(
                mlp_probe['rankings'],
                relevant_by_query,
                split_by_query,
                'train',
            ),
        }

    best_eval_policies = sorted(
        (
            (name, rows['eval'])
            for name, rows in policy_metrics.items()
        ),
        key=lambda item: (
            item[1].get('recall@100', 0.0),
            item[1].get('map@100', 0.0),
        ),
        reverse=True,
    )[:12]

    best = best_eval_policies[0][1] if best_eval_policies else {}
    dense = baseline_metrics.get('dense', {}).get('eval', {})
    raw_sae = policy_metrics.get('sae_sae_score_rerank', {}).get('eval', {})
    interpretation = []
    if best.get('recall@100', 0.0) > dense.get('recall@100', 0.0):
        interpretation.append(
            '- A DF-aware sparse scorer can beat dense on the eval split. '
            'The next step should move the scorer into training/serving.',
        )
    elif best.get('recall@100', 0.0) > raw_sae.get('recall@100', 0.0) + 0.02:
        interpretation.append(
            '- Runtime-safe sparse/BM25 features give a real lift over raw '
            'SAE, but do not close the dense gap. This supports a stronger '
            'learned top100 compression objective rather than another broad '
            'Stage-A retrain.',
        )
    else:
        interpretation.append(
            '- Simple DF-aware sparse score transforms do not materially '
            'improve top100. The blocker likely needs learned candidate '
            'promotion features or stronger qrel-aware ranking training.',
        )

    payload = {
        'baseline_metrics': baseline_metrics,
        'best_eval_policies': best_eval_policies,
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'data': {
            'documents': len(doc_ids),
            'queries': len(query_ids),
            'top_k': args.top_k,
        },
        'elapsed_seconds': time.perf_counter() - started,
        'interpretation': interpretation,
        'linear_feature_names': linear_feature_names,
        'linear_probe': linear_probe['summary'],
        'mlp_probe': mlp_probe['summary'],
        'policy_metrics': policy_metrics,
    }
    write_json(args.output_dir / 'm150_c8_scorer_probe.json', payload)
    (args.output_dir / 'm150_c8_scorer_probe.md').write_text(
        build_report(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'best_eval_policies': best_eval_policies[:5],
        'output_dir': str(args.output_dir),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
