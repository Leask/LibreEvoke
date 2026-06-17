#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from research_sae_common import write_json
from research_sae_m110_full_corpus_index_eval import evaluate_rankings


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_'-]*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M1020 smoke: train a token-hidden-state sparse autoencoder, '
            'pool token atoms into document/query postings, and score them '
            'with BM25/IDF.'
        ),
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--qrels-path', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument(
        '--model-id',
        default='perplexity-ai/pplx-embed-v1-0.6B',
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=1020)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--hidden-batch-size', type=int, default=16)
    parser.add_argument('--train-max-docs', type=int, default=1500)
    parser.add_argument('--train-max-queries', type=int, default=512)
    parser.add_argument('--max-train-tokens', type=int, default=180000)
    parser.add_argument('--latent-dims', type=int, default=4096)
    parser.add_argument('--token-active-k', type=int, default=8)
    parser.add_argument('--doc-post-active-k', type=int, default=96)
    parser.add_argument('--query-post-active-k', type=int, default=80)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--train-batch-size', type=int, default=1024)
    parser.add_argument('--learning-rate', type=float, default=1.0e-3)
    parser.add_argument('--activation-l1', type=float, default=1.0e-5)
    parser.add_argument('--head-usage-penalty', type=float, default=0.02)
    parser.add_argument('--usage-entropy-bonus', type=float, default=0.002)
    parser.add_argument('--bm25-k1', type=float, default=1.5)
    parser.add_argument('--bm25-b', type=float, default=0.75)
    parser.add_argument(
        '--sae-scale',
        type=float,
        action='append',
        default=[],
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--trust-remote-code',
        action='store_true',
        help='Pass trust_remote_code=True to Hugging Face loaders.',
    )
    parser.add_argument(
        '--clearml-project',
        default='ii42-m1000',
        help='Optional ClearML project name. Empty disables ClearML.',
    )
    parser.add_argument(
        '--clearml-task-name',
        default='m1020-token-hidden-posting-sae',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1020_token_hidden] {message}', flush=True)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f'no rows in {path}')
    return rows


def load_qrels(path: Path) -> dict[str, set[str]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {
        str(query_id): {
            str(doc_id)
            for doc_id, score in values.items()
            if float(score) > 0.0
        }
        for query_id, values in payload.items()
    }


def jsonable_config(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            config[key] = str(value)
        elif isinstance(value, list):
            config[key] = [
                str(item) if isinstance(item, Path) else item
                for item in value
            ]
        else:
            config[key] = value
    return config


def resolve_device(name: str) -> torch.device:
    if name == 'cuda':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'mps':
        mps = getattr(torch.backends, 'mps', None)
        if mps is not None and mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(name)


def init_clearml(args: argparse.Namespace) -> Any | None:
    if not args.clearml_project:
        return None
    try:
        from clearml import Task
    except Exception as exc:  # pragma: no cover - optional runtime dependency.
        log(f'ClearML unavailable: {exc}')
        return None
    try:
        task = Task.init(
            project_name=args.clearml_project,
            task_name=args.clearml_task_name,
            reuse_last_task_id=False,
        )
        task.connect(vars(args))
        return task
    except Exception as exc:  # pragma: no cover - optional runtime dependency.
        log(f'ClearML init failed; continuing without tracking: {exc}')
        return None


def load_hf_model(args: argparse.Namespace, device: torch.device) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModel.from_pretrained(
        args.model_id,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.float32,
    )
    model.to(device)
    model.eval()
    return tokenizer, model


def text_of(row: Mapping[str, Any]) -> str:
    title = str(row.get('title') or '').strip()
    text = str(row.get('text') or '').strip()
    if title and text:
        return f'{title}\n{text}'
    return title or text


def tokenize_text(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@torch.no_grad()
def hidden_state_batches(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> Iterable[list[torch.Tensor]]:
    for start in range(0, len(texts), batch_size):
        batch_texts = list(texts[start:start + batch_size])
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
            return_special_tokens_mask=True,
        )
        special = encoded.pop('special_tokens_mask', None)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        output = model(**encoded)
        hidden = output.last_hidden_state.detach().float().cpu()
        attention = encoded['attention_mask'].detach().cpu().bool()
        if special is not None:
            non_special = ~special.bool()
            mask = attention & non_special
        else:
            mask = attention
        rows: list[torch.Tensor] = []
        for item_hidden, item_mask in zip(hidden, mask):
            values = item_hidden[item_mask]
            if values.numel() == 0:
                values = item_hidden[attention[0]][:1]
            rows.append(values)
        yield rows


def collect_training_tokens(
    *,
    doc_rows: Sequence[dict[str, Any]],
    query_rows: Sequence[dict[str, Any]],
    qrels: Mapping[str, set[str]],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> torch.Tensor:
    rng = random.Random(args.seed)
    query_ids = set(qrels)
    evaluable_queries = [
        row for row in query_rows
        if str(row.get('id')) in query_ids
    ]
    doc_sample = list(doc_rows)
    query_sample = list(evaluable_queries)
    rng.shuffle(doc_sample)
    rng.shuffle(query_sample)
    doc_sample = doc_sample[:args.train_max_docs]
    query_sample = query_sample[:args.train_max_queries]
    texts = [text_of(row) for row in doc_sample + query_sample]
    tokens: list[torch.Tensor] = []
    count = 0
    for hidden_rows in hidden_state_batches(
        texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=args.hidden_batch_size,
        max_length=args.max_length,
    ):
        for values in hidden_rows:
            if values.shape[0] == 0:
                continue
            tokens.append(values)
            count += int(values.shape[0])
            if count >= args.max_train_tokens:
                matrix = torch.cat(tokens, dim=0)[:args.max_train_tokens]
                log(f'collected train token states={len(matrix)}')
                return matrix
    if not tokens:
        raise ValueError('no token hidden states collected')
    matrix = torch.cat(tokens, dim=0)
    log(f'collected train token states={len(matrix)}')
    return matrix


class TopKTokenSAE(nn.Module):
    def __init__(self, input_dim: int, latent_dims: int, active_k: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dims = latent_dims
        self.active_k = active_k
        self.encoder = nn.Linear(input_dim, latent_dims)
        self.decoder = nn.Linear(latent_dims, input_dim, bias=False)
        nn.init.kaiming_uniform_(self.encoder.weight, a=math.sqrt(5.0))
        nn.init.normal_(self.decoder.weight, std=0.02)

    def encode_dense(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(inputs))

    def encode_topk(self, inputs: torch.Tensor) -> torch.Tensor:
        dense = self.encode_dense(inputs)
        k = min(self.active_k, dense.shape[1])
        values, indices = torch.topk(dense, k=k, dim=1)
        sparse = torch.zeros_like(dense)
        sparse.scatter_(1, indices, values)
        return sparse

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sparse = self.encode_topk(inputs)
        reconstructed = self.decoder(sparse)
        return reconstructed, sparse


def normalize_rows(matrix: torch.Tensor) -> torch.Tensor:
    return F.normalize(matrix.float(), p=2, dim=1)


def train_sae(
    matrix: torch.Tensor,
    *,
    args: argparse.Namespace,
    device: torch.device,
    task: Any | None,
) -> TopKTokenSAE:
    matrix = normalize_rows(matrix)
    input_dim = int(matrix.shape[1])
    model = TopKTokenSAE(
        input_dim=input_dim,
        latent_dims=args.latent_dims,
        active_k=args.token_active_k,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    total_steps = 0
    for epoch in range(args.epochs):
        perm = torch.randperm(len(matrix), generator=generator)
        losses: list[float] = []
        recon_losses: list[float] = []
        usage_losses: list[float] = []
        for start in range(0, len(matrix), args.train_batch_size):
            batch = matrix[perm[start:start + args.train_batch_size]].to(device)
            reconstructed, sparse = model(batch)
            recon_loss = F.mse_loss(reconstructed, batch)
            l1_loss = sparse.mean() * args.activation_l1
            active = (sparse > 0.0).float()
            prob = active.mean(dim=0)
            head_penalty = (prob * prob).sum() * args.head_usage_penalty
            entropy = -(prob * (prob + 1.0e-8).log()).sum()
            entropy_bonus = -args.usage_entropy_bonus * entropy
            loss = recon_loss + l1_loss + head_penalty + entropy_bonus
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_steps += 1
            losses.append(float(loss.detach().cpu()))
            recon_losses.append(float(recon_loss.detach().cpu()))
            usage_losses.append(float(head_penalty.detach().cpu()))
        metrics = {
            'loss': average(losses),
            'recon_loss': average(recon_losses),
            'head_usage_penalty': average(usage_losses),
        }
        log(
            'epoch '
            f'{epoch + 1}/{args.epochs} '
            f"loss={metrics['loss']:.6f} "
            f"recon={metrics['recon_loss']:.6f}",
        )
        if task is not None:
            logger = task.get_logger()
            for key, value in metrics.items():
                logger.report_scalar(
                    'train',
                    key,
                    value=value,
                    iteration=epoch + 1,
                )
    return model


def average(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def clip_vector(
    values: Mapping[int, float],
    *,
    active_k: int,
) -> list[tuple[int, float]]:
    if active_k <= 0 or len(values) <= active_k:
        items = values.items()
    else:
        items = heapq.nlargest(
            active_k,
            values.items(),
            key=lambda item: (abs(float(item[1])), -int(item[0])),
        )
    return [
        (int(atom), float(weight))
        for atom, weight in sorted(items)
        if float(weight) > 0.0
    ]


@torch.no_grad()
def pool_text_atoms(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    hf_model: Any,
    sae: TopKTokenSAE,
    device: torch.device,
    hidden_batch_size: int,
    max_length: int,
    post_active_k: int,
) -> list[list[tuple[int, float]]]:
    vectors: list[list[tuple[int, float]]] = []
    sae.eval()
    for hidden_rows in hidden_state_batches(
        texts,
        tokenizer=tokenizer,
        model=hf_model,
        device=device,
        batch_size=hidden_batch_size,
        max_length=max_length,
    ):
        for states in hidden_rows:
            states = normalize_rows(states).to(device)
            sparse = sae.encode_topk(states).detach().cpu()
            pooled: dict[int, float] = defaultdict(float)
            indices = sparse.nonzero(as_tuple=False)
            for row, atom in indices.tolist():
                pooled[int(atom)] += float(sparse[row, atom])
            vectors.append(clip_vector(pooled, active_k=post_active_k))
    return vectors


def bm25_idf(df: int, doc_count: int) -> float:
    return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))


def bm25_impact(
    *,
    tf: float,
    doc_len: float,
    avgdl: float,
    idf: float,
    k1: float,
    b: float,
) -> float:
    denom = tf + k1 * (1.0 - b + b * doc_len / max(1.0e-8, avgdl))
    return idf * (tf * (k1 + 1.0)) / max(1.0e-8, denom)


def build_atom_index(
    doc_ids: Sequence[str],
    vectors: Sequence[Sequence[tuple[int, float]]],
) -> dict[str, Any]:
    df: Counter[int] = Counter()
    doc_lens: list[float] = []
    postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for doc_index, vector in enumerate(vectors):
        df.update(atom for atom, _weight in vector)
        doc_lens.append(sum(max(0.0, weight) for _atom, weight in vector))
        for atom, weight in vector:
            if weight > 0.0:
                postings[int(atom)].append((doc_index, float(weight)))
    return {
        'doc_ids': list(doc_ids),
        'df': df,
        'doc_lens': doc_lens,
        'avgdl': average(doc_lens),
        'postings': postings,
    }


def update_heap(
    heap: list[tuple[float, str]],
    *,
    score: float,
    doc_id: str,
    top_k: int,
) -> None:
    item = (float(score), doc_id)
    if len(heap) < top_k:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def atom_bm25_rankings(
    query_vectors: Sequence[Sequence[tuple[int, float]]],
    index: Mapping[str, Any],
    *,
    top_k: int,
    k1: float,
    b: float,
) -> tuple[list[list[tuple[str, float]]], list[dict[int, float]], dict[str, float]]:
    doc_ids = index['doc_ids']
    postings = index['postings']
    doc_lens = index['doc_lens']
    avgdl = float(index['avgdl'])
    df = index['df']
    doc_count = len(doc_ids)
    rankings: list[list[tuple[str, float]]] = []
    score_maps: list[dict[int, float]] = []
    touched_docs: list[int] = []
    touched_postings: list[int] = []
    for query_vector in query_vectors:
        scores: dict[int, float] = defaultdict(float)
        postings_seen = 0
        max_q = max((abs(weight) for _atom, weight in query_vector), default=1.0)
        for atom, query_weight in query_vector:
            idf = bm25_idf(int(df.get(int(atom), 0)), doc_count)
            q_weight = abs(float(query_weight)) / max(1.0e-8, max_q)
            for doc_index, tf in postings.get(int(atom), []):
                postings_seen += 1
                scores[doc_index] += q_weight * bm25_impact(
                    tf=max(0.0, float(tf)),
                    doc_len=max(0.0, float(doc_lens[doc_index])),
                    avgdl=avgdl,
                    idf=idf,
                    k1=k1,
                    b=b,
                )
        heap: list[tuple[float, str]] = []
        for doc_index, score in scores.items():
            update_heap(
                heap,
                score=score,
                doc_id=doc_ids[doc_index],
                top_k=top_k,
            )
        rankings.append([
            (doc_id, score)
            for score, doc_id in sorted(heap, reverse=True)
        ])
        score_maps.append(dict(scores))
        touched_docs.append(len(scores))
        touched_postings.append(postings_seen)
    return rankings, score_maps, {
        'avg_touched_docs': average(touched_docs),
        'avg_postings_touched': average(touched_postings),
    }


def build_lexical_index(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    doc_ids: list[str] = []
    doc_lens: list[float] = []
    doc_counts: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for row in rows:
        doc_ids.append(str(row.get('id')))
        counts = Counter(tokenize_text(text_of(row)))
        doc_counts.append(counts)
        doc_lens.append(float(sum(counts.values())))
        df.update(counts)
    postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for doc_index, counts in enumerate(doc_counts):
        for term, tf in counts.items():
            postings[term].append((doc_index, float(tf)))
    return {
        'doc_ids': doc_ids,
        'doc_lens': doc_lens,
        'avgdl': average(doc_lens),
        'df': df,
        'postings': postings,
    }


def lexical_rankings(
    query_rows: Sequence[dict[str, Any]],
    index: Mapping[str, Any],
    *,
    top_k: int,
    k1: float,
    b: float,
) -> tuple[list[list[tuple[str, float]]], list[dict[int, float]], dict[str, float]]:
    doc_ids = index['doc_ids']
    postings = index['postings']
    doc_lens = index['doc_lens']
    avgdl = float(index['avgdl'])
    df = index['df']
    doc_count = len(doc_ids)
    rankings: list[list[tuple[str, float]]] = []
    score_maps: list[dict[int, float]] = []
    touched_docs: list[int] = []
    touched_postings: list[int] = []
    for row in query_rows:
        terms = sorted(set(tokenize_text(text_of(row))))
        scores: dict[int, float] = defaultdict(float)
        postings_seen = 0
        for term in terms:
            idf = bm25_idf(int(df.get(term, 0)), doc_count)
            for doc_index, tf in postings.get(term, []):
                postings_seen += 1
                scores[doc_index] += bm25_impact(
                    tf=float(tf),
                    doc_len=float(doc_lens[doc_index]),
                    avgdl=avgdl,
                    idf=idf,
                    k1=k1,
                    b=b,
                )
        heap: list[tuple[float, str]] = []
        for doc_index, score in scores.items():
            update_heap(
                heap,
                score=score,
                doc_id=doc_ids[doc_index],
                top_k=top_k,
            )
        rankings.append([
            (doc_id, score)
            for score, doc_id in sorted(heap, reverse=True)
        ])
        score_maps.append(dict(scores))
        touched_docs.append(len(scores))
        touched_postings.append(postings_seen)
    return rankings, score_maps, {
        'avg_touched_docs': average(touched_docs),
        'avg_postings_touched': average(touched_postings),
    }


def normalize_scores(scores: Mapping[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    max_score = max(abs(value) for value in scores.values())
    if max_score <= 0.0:
        return {key: 0.0 for key in scores}
    return {key: float(value) / max_score for key, value in scores.items()}


def unified_rankings(
    *,
    doc_ids: Sequence[str],
    lexical_scores: Sequence[Mapping[int, float]],
    atom_scores: Sequence[Mapping[int, float]],
    scale: float,
    top_k: int,
) -> tuple[list[list[tuple[str, float]]], dict[str, float]]:
    rankings: list[list[tuple[str, float]]] = []
    touched_docs: list[int] = []
    for lex, sae in zip(lexical_scores, atom_scores):
        lex_norm = normalize_scores(lex)
        sae_norm = normalize_scores(sae)
        candidate_ids = set(lex_norm) | set(sae_norm)
        heap: list[tuple[float, str]] = []
        for doc_index in candidate_ids:
            score = lex_norm.get(doc_index, 0.0) + scale * sae_norm.get(
                doc_index,
                0.0,
            )
            update_heap(
                heap,
                score=score,
                doc_id=doc_ids[doc_index],
                top_k=top_k,
            )
        rankings.append([
            (doc_id, score)
            for score, doc_id in sorted(heap, reverse=True)
        ])
        touched_docs.append(len(candidate_ids))
    return rankings, {'avg_touched_docs': average(touched_docs)}


def evaluate(
    query_ids: Sequence[str],
    rankings: Sequence[Sequence[tuple[str, float]]],
    qrels: Mapping[str, set[str]],
    *,
    top_k: int,
) -> dict[str, float]:
    _ = top_k
    relevant = [qrels[query_id] for query_id in query_ids]
    metrics = evaluate_rankings(
        rankings,
        relevant,
    )
    return {
        'recall_at_100': float(metrics.get('recall@100', 0.0)),
        'mrr_at_20': float(metrics.get('mrr@20', 0.0)),
        'ndcg_at_10': float(metrics.get('ndcg@10', 0.0)),
        'map_at_100': float(metrics.get('map@100', 0.0)),
    }


def df_diagnostics(index: Mapping[str, Any]) -> dict[str, float]:
    dfs = [int(value) for value in index['df'].values()]
    doc_count = max(1, len(index['doc_ids']))
    if not dfs:
        return {
            'active_atoms': 0.0,
            'max_df_ratio': 0.0,
            'head_1pct_df_ratio': 0.0,
            'avg_df': 0.0,
        }
    dfs_sorted = sorted(dfs, reverse=True)
    head_n = max(1, int(math.ceil(len(dfs_sorted) * 0.01)))
    return {
        'active_atoms': float(len(dfs)),
        'max_df_ratio': float(dfs_sorted[0] / doc_count),
        'head_1pct_df_ratio': float(sum(dfs_sorted[:head_n]) / (doc_count * head_n)),
        'avg_df': float(sum(dfs) / len(dfs)),
    }


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    task = init_clearml(args)
    device = resolve_device(args.device)
    log(f'using device={device}')
    qrels = load_qrels(args.qrels_path)
    doc_rows = load_rows(args.dataset_root / 'documents.input.jsonl')
    query_rows_all = load_rows(args.dataset_root / 'queries.input.jsonl')
    qrel_queries = set(qrels)
    query_rows = [
        row for row in query_rows_all
        if str(row.get('id')) in qrel_queries
    ]
    if len(query_rows) != len(qrels):
        found = {str(row.get('id')) for row in query_rows}
        missing = sorted(qrel_queries - found)
        raise ValueError(f'missing qrel queries: {missing[:10]}')
    log(f'docs={len(doc_rows)} eval_queries={len(query_rows)}')
    tokenizer, hf_model = load_hf_model(args, device)
    train_tokens = collect_training_tokens(
        doc_rows=doc_rows,
        query_rows=query_rows,
        qrels=qrels,
        tokenizer=tokenizer,
        model=hf_model,
        device=device,
        args=args,
    )
    sae = train_sae(train_tokens, args=args, device=device, task=task)
    doc_texts = [text_of(row) for row in doc_rows]
    query_texts = [text_of(row) for row in query_rows]
    log('encoding document token atoms')
    doc_vectors = pool_text_atoms(
        doc_texts,
        tokenizer=tokenizer,
        hf_model=hf_model,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        post_active_k=args.doc_post_active_k,
    )
    log('encoding query token atoms')
    query_vectors = pool_text_atoms(
        query_texts,
        tokenizer=tokenizer,
        hf_model=hf_model,
        sae=sae,
        device=device,
        hidden_batch_size=args.hidden_batch_size,
        max_length=args.max_length,
        post_active_k=args.query_post_active_k,
    )
    doc_ids = [str(row.get('id')) for row in doc_rows]
    query_ids = [str(row.get('id')) for row in query_rows]
    atom_index = build_atom_index(doc_ids, doc_vectors)
    atom_rankings, atom_score_maps, atom_cost = atom_bm25_rankings(
        query_vectors,
        atom_index,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    lexical_index = build_lexical_index(doc_rows)
    lex_rankings, lex_score_maps, lex_cost = lexical_rankings(
        query_rows,
        lexical_index,
        top_k=args.top_k,
        k1=args.bm25_k1,
        b=args.bm25_b,
    )
    scales = args.sae_scale or [0.5, 1.0, 2.0]
    rows: dict[str, Any] = {}
    rows['lexical_bm25'] = {
        'metrics': evaluate(query_ids, lex_rankings, qrels, top_k=args.top_k),
        'cost': lex_cost,
    }
    rows['token_hidden_sae_bm25'] = {
        'metrics': evaluate(query_ids, atom_rankings, qrels, top_k=args.top_k),
        'cost': atom_cost,
    }
    for scale in scales:
        unified, cost = unified_rankings(
            doc_ids=doc_ids,
            lexical_scores=lex_score_maps,
            atom_scores=atom_score_maps,
            scale=scale,
            top_k=args.top_k,
        )
        rows[f'unified_scale_{scale:g}'] = {
            'metrics': evaluate(query_ids, unified, qrels, top_k=args.top_k),
            'cost': cost,
        }
    payload = {
        'config': jsonable_config(args),
        'dataset': args.dataset,
        'docs': len(doc_rows),
        'queries': len(query_rows),
        'train_tokens': int(train_tokens.shape[0]),
        'hidden_dim': int(train_tokens.shape[1]),
        'atom_df': df_diagnostics(atom_index),
        'avg_doc_active_atoms': average([len(row) for row in doc_vectors]),
        'avg_query_active_atoms': average([len(row) for row in query_vectors]),
        'rows': rows,
    }
    write_json(args.output_json, payload)
    if task is not None:
        logger = task.get_logger()
        for row_name, row in rows.items():
            for metric, value in row['metrics'].items():
                logger.report_scalar(row_name, metric, value=value, iteration=0)
    log(f'wrote {args.output_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
