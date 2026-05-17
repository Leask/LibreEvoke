#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch import nn
from torch.utils.data import DataLoader, Dataset

from benchmark_sae_quality_matrix import quality_metrics
from research_sae_common import (
    EmbeddingRecord,
    LatentRecord,
    bm25_rankings,
    dense_rankings,
    ensure_dir,
    load_embedding_records,
    load_latent_records,
    write_json,
    write_latent_records,
)
from research_sae_unified_sparse_eval import (
    build_bm25_postings_for_mode,
    build_sae_postings,
    run_unified_sparse,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = (
    Path('/Volumes/Betty/Tmp') / 'psql_bm25s_sae_beir15_shared'
)
DEFAULT_CACHE_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm28-pretrained-text-atom-cache'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m28/pretrained-text-atom'
DEFAULT_STABLE_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_reports')
    / 'm28-pretrained-text-atom'
)
DEFAULT_DATASETS = [
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
]
DEFAULT_TRAIN_DATASETS = [
    'scifact',
    'scidocs',
    'nfcorpus',
    'arguana',
    'fiqa',
]
METRIC_KEYS = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']


@dataclass(frozen=True)
class FeatureExample:
    record_id: str
    feature: np.ndarray
    kind: int
    dimensions: list[int]
    weights: list[float]


@dataclass(frozen=True)
class PairExample:
    query_id: str
    positive_id: str
    negative_id: str


class FeatureAtomDataset(Dataset[FeatureExample]):
    def __init__(self, examples: Sequence[FeatureExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> FeatureExample:
        return self.examples[index]


def collate_feature_examples(rows: Sequence[FeatureExample]) -> dict[str, Any]:
    return {
        'record_ids': [row.record_id for row in rows],
        'features': torch.tensor(
            np.stack([row.feature for row in rows]),
            dtype=torch.float32,
        ),
        'kinds': torch.tensor([row.kind for row in rows], dtype=torch.long),
        'dimensions': [row.dimensions for row in rows],
        'weights': [row.weights for row in rows],
    }


class FeatureAtomEncoder(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        latent_dims: int,
        dropout: float,
        value_scale: float,
    ) -> None:
        super().__init__()
        self.latent_dims = latent_dims
        self.value_scale = value_scale
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.doc_support = nn.Linear(hidden_dim, latent_dims)
        self.query_support = nn.Linear(hidden_dim, latent_dims)
        self.doc_value = nn.Linear(hidden_dim, latent_dims)
        self.query_value = nn.Linear(hidden_dim, latent_dims)

    def forward(
        self,
        features: torch.Tensor,
        kinds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(features)
        doc_support = self.doc_support(hidden)
        query_support = self.query_support(hidden)
        doc_value = self.doc_value(hidden)
        query_value = self.query_value(hidden)
        is_query = kinds.bool().unsqueeze(1)
        support_logits = torch.where(is_query, query_support, doc_support)
        value_raw = torch.where(is_query, query_value, doc_value)
        return support_logits, torch.sigmoid(value_raw) * self.value_scale

    def soft_atoms(
        self,
        features: torch.Tensor,
        kinds: torch.Tensor,
    ) -> torch.Tensor:
        support_logits, values = self(features, kinds)
        return torch.sigmoid(support_logits) * values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Train a frozen-pretrained-text feature -> SAE atoms M28 reset '
            'student. This is a model research harness, not product SQL/API.'
        ),
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument(
        '--train-datasets',
        nargs='+',
        default=DEFAULT_TRAIN_DATASETS,
    )
    parser.add_argument('--teacher-run', default='shared_sae_16384_64')
    parser.add_argument('--latent-dims', type=int, default=16384)
    parser.add_argument('--active-dims', type=int, default=96)
    parser.add_argument('--doc-active-dims', type=int, default=128)
    parser.add_argument('--query-active-dims', type=int, default=96)
    parser.add_argument(
        '--sentence-model',
        default='sentence-transformers/all-MiniLM-L6-v2',
    )
    parser.add_argument('--cache-root', type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--stable-root', type=Path, default=DEFAULT_STABLE_ROOT)
    parser.add_argument('--hidden-dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--negative-dims', type=int, default=512)
    parser.add_argument('--pos-weight', type=float, default=32.0)
    parser.add_argument('--support-loss-weight', type=float, default=1.0)
    parser.add_argument('--value-loss-weight', type=float, default=8.0)
    parser.add_argument('--pair-loss-weight', type=float, default=0.1)
    parser.add_argument('--pair-margin', type=float, default=0.25)
    parser.add_argument('--pairs-per-query', type=int, default=2)
    parser.add_argument('--hard-negative-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument(
        '--student-sae-weight-grid',
        default='0.25,0.5,0.75,1.0',
    )
    parser.add_argument('--teacher-sae-weight', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--encode-batch-size', type=int, default=128)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--seed', type=int, default=37)
    parser.add_argument('--max-train-examples', type=int, default=0)
    return parser.parse_args()


def parse_float_csv(value: str) -> list[float]:
    rows = [float(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one float')
    return rows


def model_slug(value: str) -> str:
    return ''.join(ch if ch.isalnum() else '-' for ch in value).strip('-')


def load_quality_qrels(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text(encoding='utf-8'))


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def ensure_sentence_features(
    *,
    model: SentenceTransformer,
    model_name: str,
    records: Sequence[EmbeddingRecord],
    dataset: str,
    split: str,
    cache_root: Path,
    batch_size: int,
) -> tuple[list[str], np.ndarray]:
    cache_dir = cache_root / model_slug(model_name) / dataset
    ensure_dir(cache_dir)
    ids_path = cache_dir / f'{split}_ids.json'
    features_path = cache_dir / f'{split}_features.npy'
    if ids_path.exists() and features_path.exists():
        ids = json.loads(ids_path.read_text(encoding='utf-8'))
        features = np.load(features_path)
        if ids == [record.record_id for record in records]:
            return ids, features.astype(np.float32, copy=False)

    texts = [record.text for record in records]
    features = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32, copy=False)
    ids = [record.record_id for record in records]
    ids_path.write_text(json.dumps(ids) + '\n', encoding='utf-8')
    np.save(features_path, features)
    return ids, features


def records_by_id(
    records: Sequence[LatentRecord],
) -> dict[str, LatentRecord]:
    return {record.record_id: record for record in records}


def feature_examples(
    *,
    records: Sequence[EmbeddingRecord],
    features: np.ndarray,
    latents: Sequence[LatentRecord],
    kind: int,
) -> list[FeatureExample]:
    latent_by_id = records_by_id(latents)
    examples: list[FeatureExample] = []
    for record, feature in zip(records, features):
        latent = latent_by_id.get(record.record_id)
        if latent is None:
            continue
        examples.append(
            FeatureExample(
                record_id=record.record_id,
                feature=feature,
                kind=kind,
                dimensions=latent.dimensions,
                weights=latent.weights,
            )
        )
    return examples


def make_feature_index(
    *,
    records: Sequence[EmbeddingRecord],
    features: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        record.record_id: feature
        for record, feature in zip(records, features)
    }


def build_pair_examples(
    *,
    documents: Sequence[EmbeddingRecord],
    queries: Sequence[EmbeddingRecord],
    quality_qrels: dict[str, dict[str, float]],
    pairs_per_query: int,
    hard_negative_k: int,
) -> list[PairExample]:
    if pairs_per_query <= 0:
        return []
    doc_ids = {record.record_id for record in documents}
    bm25 = bm25_rankings(
        documents,
        queries,
        top_k=max(1, hard_negative_k),
    )
    dense = dense_rankings(
        documents,
        queries,
        top_k=max(1, hard_negative_k),
    )
    pairs: list[PairExample] = []
    for query in queries:
        qrel = quality_qrels.get(query.record_id, {})
        positives = [
            doc_id
            for doc_id, score in qrel.items()
            if float(score) > 0.0 and doc_id in doc_ids
        ]
        if not positives:
            continue
        negatives = []
        for ranking in (bm25, dense):
            negatives.extend(
                doc_id
                for doc_id, _score in ranking.get(query.record_id, [])
                if doc_id not in positives and doc_id in doc_ids
            )
        deduped_negatives = list(dict.fromkeys(negatives))
        if not deduped_negatives:
            continue
        for index in range(pairs_per_query):
            pairs.append(
                PairExample(
                    query_id=query.record_id,
                    positive_id=positives[index % len(positives)],
                    negative_id=deduped_negatives[
                        index % len(deduped_negatives)
                    ],
                )
            )
    return pairs


def make_targets(
    *,
    dims: Sequence[Sequence[int]],
    weights: Sequence[Sequence[float]],
    latent_dims: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    value_targets = torch.zeros(
        (len(dims), latent_dims),
        dtype=torch.float32,
        device=device,
    )
    active_mask = torch.zeros_like(value_targets, dtype=torch.bool)
    for row_index, (row_dims, row_weights) in enumerate(zip(dims, weights)):
        if not row_dims:
            continue
        index = torch.tensor(row_dims, dtype=torch.long, device=device)
        value = torch.tensor(row_weights, dtype=torch.float32, device=device)
        active_mask[row_index, index] = True
        value_targets[row_index, index] = value
    return value_targets, active_mask


def sampled_support_loss(
    *,
    logits: torch.Tensor,
    dims: Sequence[Sequence[int]],
    latent_dims: int,
    negative_dims: int,
    pos_weight: float,
    device: torch.device,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row_index, row_dims in enumerate(dims):
        positives = sorted({int(dim) for dim in row_dims})
        positive_set = set(positives)
        if positives:
            pos_index = torch.tensor(
                positives,
                dtype=torch.long,
                device=device,
            )
            losses.append(
                torch.nn.functional.softplus(
                    -logits[row_index, pos_index],
                ).mean()
                * pos_weight
            )
        negatives: list[int] = []
        while len(negatives) < negative_dims:
            value = random.randrange(latent_dims)
            if value not in positive_set:
                negatives.append(value)
        neg_index = torch.tensor(negatives, dtype=torch.long, device=device)
        losses.append(
            torch.nn.functional.softplus(
                logits[row_index, neg_index],
            ).mean()
        )
    return torch.stack(losses).mean()


def value_loss(
    *,
    values: torch.Tensor,
    dims: Sequence[Sequence[int]],
    weights: Sequence[Sequence[float]],
    device: torch.device,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for row_index, (row_dims, row_weights) in enumerate(zip(dims, weights)):
        if not row_dims:
            continue
        index = torch.tensor(row_dims, dtype=torch.long, device=device)
        target = torch.tensor(row_weights, dtype=torch.float32, device=device)
        losses.append(torch.mean((values[row_index, index] - target) ** 2))
    if not losses:
        return torch.zeros((), dtype=torch.float32, device=device)
    return torch.stack(losses).mean()


def pair_loss(
    *,
    model: FeatureAtomEncoder,
    pairs: Sequence[PairExample],
    query_features: dict[str, np.ndarray],
    doc_features: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
) -> torch.Tensor:
    if not pairs:
        return torch.zeros((), dtype=torch.float32, device=device)
    q = torch.tensor(
        np.stack([query_features[pair.query_id] for pair in pairs]),
        dtype=torch.float32,
        device=device,
    )
    pos = torch.tensor(
        np.stack([doc_features[pair.positive_id] for pair in pairs]),
        dtype=torch.float32,
        device=device,
    )
    neg = torch.tensor(
        np.stack([doc_features[pair.negative_id] for pair in pairs]),
        dtype=torch.float32,
        device=device,
    )
    q_atoms = model.soft_atoms(
        q,
        torch.ones(len(pairs), dtype=torch.long, device=device),
    )
    pos_atoms = model.soft_atoms(
        pos,
        torch.zeros(len(pairs), dtype=torch.long, device=device),
    )
    neg_atoms = model.soft_atoms(
        neg,
        torch.zeros(len(pairs), dtype=torch.long, device=device),
    )
    positive_scores = torch.sum(q_atoms * pos_atoms, dim=1)
    negative_scores = torch.sum(q_atoms * neg_atoms, dim=1)
    return torch.nn.functional.softplus(
        args.pair_margin + negative_scores - positive_scores,
    ).mean()


def train_model(
    *,
    examples: list[FeatureExample],
    pair_examples: list[PairExample],
    query_features: dict[str, np.ndarray],
    doc_features: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[FeatureAtomEncoder, list[dict[str, float]]]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.max_train_examples > 0:
        rng = random.Random(args.seed)
        rng.shuffle(examples)
        examples = examples[: args.max_train_examples]
    input_dim = int(examples[0].feature.shape[0])
    model = FeatureAtomEncoder(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        latent_dims=args.latent_dims,
        dropout=args.dropout,
        value_scale=1.0,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1.0e-4,
    )
    loader = DataLoader(
        FeatureAtomDataset(examples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_feature_examples,
    )
    pair_rng = random.Random(args.seed + 11)
    metrics: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        totals: dict[str, list[float]] = defaultdict(list)
        for batch in loader:
            features = batch['features'].to(device)
            kinds = batch['kinds'].to(device)
            support_logits, values = model(features, kinds)
            sloss = sampled_support_loss(
                logits=support_logits,
                dims=batch['dimensions'],
                latent_dims=args.latent_dims,
                negative_dims=args.negative_dims,
                pos_weight=args.pos_weight,
                device=device,
            )
            vloss = value_loss(
                values=values,
                dims=batch['dimensions'],
                weights=batch['weights'],
                device=device,
            )
            ploss = torch.zeros((), dtype=torch.float32, device=device)
            if args.pair_loss_weight > 0.0 and pair_examples:
                sampled_pairs = pair_rng.sample(
                    pair_examples,
                    k=min(args.batch_size, len(pair_examples)),
                )
                ploss = pair_loss(
                    model=model,
                    pairs=sampled_pairs,
                    query_features=query_features,
                    doc_features=doc_features,
                    args=args,
                    device=device,
                )
            loss = (
                args.support_loss_weight * sloss
                + args.value_loss_weight * vloss
                + args.pair_loss_weight * ploss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals['loss'].append(float(loss.detach().cpu()))
            totals['support_loss'].append(float(sloss.detach().cpu()))
            totals['value_loss'].append(float(vloss.detach().cpu()))
            totals['pair_loss'].append(float(ploss.detach().cpu()))
        row = {
            'epoch': float(epoch),
            'elapsed_ms': (time.perf_counter() - start) * 1000.0,
            **{key: mean(value) for key, value in totals.items()},
        }
        metrics.append(row)
        print(
            f'epoch {epoch} loss={row["loss"]:.6f} '
            f'support={row["support_loss"]:.6f} '
            f'value={row["value_loss"]:.6f} pair={row["pair_loss"]:.6f}',
            flush=True,
        )
    return model, metrics


def encode_latents(
    *,
    model: FeatureAtomEncoder,
    records: Sequence[EmbeddingRecord],
    features: np.ndarray,
    kind: int,
    active_dims: int,
    args: argparse.Namespace,
) -> list[LatentRecord]:
    device = torch.device(args.device)
    output: list[LatentRecord] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(records), args.batch_size):
            chunk_records = records[start : start + args.batch_size]
            chunk = torch.tensor(
                features[start : start + args.batch_size],
                dtype=torch.float32,
                device=device,
            )
            kinds = torch.full(
                (len(chunk_records),),
                kind,
                dtype=torch.long,
                device=device,
            )
            logits, values = model(chunk, kinds)
            k = min(active_dims, args.latent_dims)
            _scores, indices = torch.topk(logits, k=k, dim=1)
            selected_values = torch.gather(values, dim=1, index=indices)
            for record, dims, weights in zip(
                chunk_records,
                indices.cpu().tolist(),
                selected_values.cpu().tolist(),
            ):
                pairs = sorted(
                    (
                        (int(dim), float(weight))
                        for dim, weight in zip(dims, weights)
                        if weight > 0.0
                    ),
                    key=lambda item: item[0],
                )
                row_weights = [weight for _dim, weight in pairs]
                output.append(
                    LatentRecord(
                        record_id=record.record_id,
                        dimensions=[dim for dim, _weight in pairs],
                        weights=row_weights,
                        norm=math.sqrt(
                            sum(weight * weight for weight in row_weights)
                        ),
                        metadata={'source': 'm28_pretrained_text_atom'},
                    )
                )
    return output


def metric_value(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    quality_qrels: dict[str, dict[str, float]],
    top_k: int,
) -> dict[str, float]:
    metrics = quality_metrics(rankings, query_ids, quality_qrels)['metrics']
    return {
        'recall@100': float(metrics.get('recall@100', 0.0)),
        'mrr@20': mrr_at_k(
            rankings=rankings,
            query_ids=query_ids,
            quality_qrels=quality_qrels,
            k=min(20, top_k),
        ),
        'ndcg@10': float(metrics.get('ndcg@10', 0.0)),
        'map@100': float(metrics.get('map@100', 0.0)),
    }


def mrr_at_k(
    *,
    rankings: dict[str, list[tuple[str, float]]],
    query_ids: Sequence[str],
    quality_qrels: dict[str, dict[str, float]],
    k: int,
) -> float:
    values: list[float] = []
    for query_id in query_ids:
        qrel = quality_qrels.get(str(query_id), {})
        relevant = {
            str(doc_id)
            for doc_id, score in qrel.items()
            if float(score) > 0.0
        }
        if not relevant:
            continue
        reciprocal = 0.0
        for rank, (doc_id, _score) in enumerate(
            rankings.get(str(query_id), [])[:k],
            start=1,
        ):
            if str(doc_id) in relevant:
                reciprocal = 1.0 / float(rank)
                break
        values.append(reciprocal)
    return mean(values)


def evaluate_dataset(
    *,
    dataset: str,
    model: FeatureAtomEncoder,
    sentence_model: SentenceTransformer,
    args: argparse.Namespace,
) -> dict[str, Any]:
    dataset_dir = args.data_root / dataset
    teacher_dir = dataset_dir / args.teacher_run
    documents = load_embedding_records(dataset_dir / 'documents.jsonl')
    queries = load_embedding_records(dataset_dir / 'queries.jsonl')
    _doc_ids, doc_features = ensure_sentence_features(
        model=sentence_model,
        model_name=args.sentence_model,
        records=documents,
        dataset=dataset,
        split='documents',
        cache_root=args.cache_root,
        batch_size=args.encode_batch_size,
    )
    _query_ids, query_features = ensure_sentence_features(
        model=sentence_model,
        model_name=args.sentence_model,
        records=queries,
        dataset=dataset,
        split='queries',
        cache_root=args.cache_root,
        batch_size=args.encode_batch_size,
    )
    teacher_doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
    teacher_query_latents = load_latent_records(
        teacher_dir / 'query_latents.jsonl',
    )
    student_doc_latents = encode_latents(
        model=model,
        records=documents,
        features=doc_features,
        kind=0,
        active_dims=args.doc_active_dims,
        args=args,
    )
    student_query_latents = encode_latents(
        model=model,
        records=queries,
        features=query_features,
        kind=1,
        active_dims=args.query_active_dims,
        args=args,
    )
    dataset_output = args.output_dir / dataset
    ensure_dir(dataset_output)
    write_latent_records(dataset_output / 'student_doc_latents.jsonl', student_doc_latents)
    write_latent_records(
        dataset_output / 'student_query_latents.jsonl',
        student_query_latents,
    )

    quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
    query_ids = [query.record_id for query in queries]
    bm25_postings, bm25_stats = build_bm25_postings_for_mode(
        documents,
        mode=args.bm25_mode,
        k1=1.2,
        b=0.75,
    )
    teacher_sae_postings, teacher_sae_stats = build_sae_postings(
        teacher_doc_latents,
        score_mode=args.score_mode,
    )
    student_sae_postings, student_sae_stats = build_sae_postings(
        student_doc_latents,
        score_mode=args.score_mode,
    )
    teacher_postings = {}
    teacher_postings.update(bm25_postings)
    teacher_postings.update(teacher_sae_postings)
    student_postings = {}
    student_postings.update(bm25_postings)
    student_postings.update(student_sae_postings)

    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {}
    rankings['teacher_16384'] = run_unified_sparse(
        documents=documents,
        queries=queries,
        query_latents=teacher_query_latents,
        postings=teacher_postings,
        combos=(('bm25', 'sae'),),
        weights={'bm25': args.bm25_weight, 'sae': args.teacher_sae_weight},
        final_k=args.top_k,
        bm25_mode=args.bm25_mode,
    )['bm25+sae']
    for weight in parse_float_csv(args.student_sae_weight_grid):
        source = f'pretrained_student_w{format_number(weight)}'
        rankings[source] = run_unified_sparse(
            documents=documents,
            queries=queries,
            query_latents=student_query_latents,
            postings=student_postings,
            combos=(('bm25', 'sae'),),
            weights={'bm25': args.bm25_weight, 'sae': weight},
            final_k=args.top_k,
            bm25_mode=args.bm25_mode,
        )['bm25+sae']

    return {
        'dataset': dataset,
        'stats': {
            'documents': len(documents),
            'queries': len(queries),
            'qrels': sum(len(row) for row in quality_qrels.values()),
        },
        'index': {
            'bm25': bm25_stats,
            'teacher_sae': teacher_sae_stats,
            'student_sae': student_sae_stats,
        },
        'rankings': {
            source: metric_value(
                rankings=rows,
                query_ids=query_ids,
                quality_qrels=quality_qrels,
                top_k=args.top_k,
            )
            for source, rows in rankings.items()
        },
    }


def format_number(value: float) -> str:
    text = f'{value:.4f}'.rstrip('0').rstrip('.')
    return text.replace('-', 'm').replace('.', 'p')


def compute_means(results: dict[str, Any]) -> dict[str, dict[str, float]]:
    sources = sorted(
        {
            source
            for result in results.values()
            for source in result['rankings']
        }
    )
    output: dict[str, dict[str, float]] = {}
    for source in sources:
        output[source] = {
            metric: mean(
                [
                    result['rankings'][source][metric]
                    for result in results.values()
                    if source in result['rankings']
                ]
            )
            for metric in METRIC_KEYS
        }
    return output


def best_student(
    means: dict[str, dict[str, float]],
) -> tuple[str, dict[str, float]]:
    rows = [
        (source, row)
        for source, row in means.items()
        if source.startswith('pretrained_student')
    ]
    if not rows:
        raise RuntimeError('no pretrained student rows')
    return max(
        rows,
        key=lambda item: (
            item[1]['ndcg@10'],
            item[1]['map@100'],
            item[1]['mrr@20'],
            item[1]['recall@100'],
        ),
    )


def make_decision(means: dict[str, dict[str, float]]) -> dict[str, Any]:
    teacher = means['teacher_16384']
    source, row = best_student(means)
    gap = {metric: teacher[metric] - row[metric] for metric in METRIC_KEYS}
    product_gate = (
        gap['recall@100'] <= 0.010
        and gap['mrr@20'] <= 0.015
        and gap['ndcg@10'] <= 0.025
        and gap['map@100'] <= 0.025
    )
    baseline = {
        'recall@100': 0.8324372235335838,
        'mrr@20': 0.8290817552686638,
        'ndcg@10': 0.7225444000239104,
        'map@100': 0.6912749089218102,
    }
    beats_baseline = (
        row['ndcg@10'] > baseline['ndcg@10']
        and row['map@100'] > baseline['map@100']
    )
    if product_gate:
        decision = 'product-research-pass'
    elif beats_baseline:
        decision = 'promote-for-next-round'
    else:
        decision = 'failed-current-gate'
    return {
        'best_student_source': source,
        'best_student': row,
        'teacher_16384': teacher,
        'current_baseline_budget16': baseline,
        'gap_to_teacher': gap,
        'decision': decision,
    }


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE M28 Pretrained Text-Atom Reset Report',
        '',
        'This report evaluates a frozen pretrained text encoder followed by '
        'a learned atom projection head. It is a T2 model-reset experiment, '
        'not a product SQL/API claim.',
        '',
        '## Mean Quality',
        '',
        '| Source | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for source, row in sorted(
        payload['means'].items(),
        key=lambda item: (-item[1]['ndcg@10'], item[0]),
    ):
        lines.append(
            f'| `{source}` | {row["recall@100"]:.4f} | '
            f'{row["mrr@20"]:.4f} | {row["ndcg@10"]:.4f} | '
            f'{row["map@100"]:.4f} |'
        )
    decision = payload['decision']
    lines.extend(
        [
            '',
            '## Decision',
            '',
            f"- Best student: `{decision['best_student_source']}`.",
            f"- T2 decision: `{decision['decision']}`.",
            f"- Gap to teacher Recall@100: "
            f"`{decision['gap_to_teacher']['recall@100']:.4f}`.",
            f"- Gap to teacher NDCG@10: "
            f"`{decision['gap_to_teacher']['ndcg@10']:.4f}`.",
            f"- Gap to teacher MAP@100: "
            f"`{decision['gap_to_teacher']['map@100']:.4f}`.",
            '',
            '## Training Loss',
            '',
            '| Epoch | Loss | Support | Value | Pair | Elapsed ms |',
            '| ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in payload['training_metrics']:
        lines.append(
            f'| {int(row["epoch"])} | {row["loss"]:.6f} | '
            f'{row["support_loss"]:.6f} | {row["value_loss"]:.6f} | '
            f'{row["pair_loss"]:.6f} | {row["elapsed_ms"]:.1f} |'
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def copy_outputs(output_dir: Path, stable_root: Path) -> None:
    ensure_dir(stable_root)
    for filename in [
        'm28_pretrained_text_atom.json',
        'summary.md',
        'pretrained_text_atom_student.pt',
    ]:
        source = output_dir / filename
        if source.exists():
            target = stable_root / filename
            if source.suffix == '.pt':
                target.write_bytes(source.read_bytes())
            else:
                target.write_text(
                    source.read_text(encoding='utf-8'),
                    encoding='utf-8',
                )


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sentence_model = SentenceTransformer(args.sentence_model, device=args.device)
    train_examples: list[FeatureExample] = []
    pair_examples: list[PairExample] = []
    query_features_for_pairs: dict[str, np.ndarray] = {}
    doc_features_for_pairs: dict[str, np.ndarray] = {}

    for dataset in args.train_datasets:
        print(f'[{dataset}] prepare train features', flush=True)
        dataset_dir = args.data_root / dataset
        teacher_dir = dataset_dir / args.teacher_run
        documents = load_embedding_records(dataset_dir / 'documents.jsonl')
        queries = load_embedding_records(dataset_dir / 'queries.jsonl')
        _doc_ids, doc_features = ensure_sentence_features(
            model=sentence_model,
            model_name=args.sentence_model,
            records=documents,
            dataset=dataset,
            split='documents',
            cache_root=args.cache_root,
            batch_size=args.encode_batch_size,
        )
        _query_ids, query_features = ensure_sentence_features(
            model=sentence_model,
            model_name=args.sentence_model,
            records=queries,
            dataset=dataset,
            split='queries',
            cache_root=args.cache_root,
            batch_size=args.encode_batch_size,
        )
        doc_latents = load_latent_records(teacher_dir / 'doc_latents.jsonl')
        query_latents = load_latent_records(teacher_dir / 'query_latents.jsonl')
        train_examples.extend(
            feature_examples(
                records=documents,
                features=doc_features,
                latents=doc_latents,
                kind=0,
            )
        )
        train_examples.extend(
            feature_examples(
                records=queries,
                features=query_features,
                latents=query_latents,
                kind=1,
            )
        )
        quality_qrels = load_quality_qrels(dataset_dir / 'quality_qrels.json')
        pair_examples.extend(
            build_pair_examples(
                documents=documents,
                queries=queries,
                quality_qrels=quality_qrels,
                pairs_per_query=args.pairs_per_query,
                hard_negative_k=args.hard_negative_k,
            )
        )
        query_features_for_pairs.update(
            make_feature_index(records=queries, features=query_features)
        )
        doc_features_for_pairs.update(
            make_feature_index(records=documents, features=doc_features)
        )

    print(
        f'train examples={len(train_examples)} pairs={len(pair_examples)}',
        flush=True,
    )
    model, training_metrics = train_model(
        examples=train_examples,
        pair_examples=pair_examples,
        query_features=query_features_for_pairs,
        doc_features=doc_features_for_pairs,
        args=args,
    )
    torch.save(
        {
            'config': vars(args),
            'state_dict': model.state_dict(),
        },
        args.output_dir / 'pretrained_text_atom_student.pt',
    )

    results = {}
    for dataset in args.datasets:
        print(f'[{dataset}] evaluate pretrained student', flush=True)
        results[dataset] = evaluate_dataset(
            dataset=dataset,
            model=model,
            sentence_model=sentence_model,
            args=args,
        )
    means = compute_means(results)
    payload = {
        'config': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'training_metrics': training_metrics,
        'results': results,
        'means': means,
        'decision': make_decision(means),
    }
    write_json(args.output_dir / 'm28_pretrained_text_atom.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    copy_outputs(args.output_dir, args.stable_root)
    print(f'wrote M28 pretrained text atom -> {args.output_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
