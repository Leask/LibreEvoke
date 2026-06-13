#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_common import write_json  # noqa: E402
from research_sae_m110_full_corpus_index_eval import (  # noqa: E402
    clip_sparse_vectors,
    load_retriever,
)


DEFAULT_HELDOUT_CORPUS_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-pre7-clean-full-corpus-input-v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Atom-level probe for Stage-D lost-good boundary failures.',
    )
    parser.add_argument('--taxonomy', type=Path, required=True)
    parser.add_argument('--heldout-corpus-root', type=Path, default=DEFAULT_HELDOUT_CORPUS_ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--checkpoint',
        action='append',
        default=[],
        help='Checkpoint spec NAME=PATH. Include D0 and comparison checkpoints.',
    )
    parser.add_argument(
        '--rankings',
        action='append',
        default=[],
        help='Rankings spec NAME=JSONL[,JSONL...]. Names should match checkpoints.',
    )
    parser.add_argument(
        '--query-set',
        choices=['stable_lost', 'lost_good', 'both'],
        default='stable_lost',
    )
    parser.add_argument('--query-limit', type=int, default=0)
    parser.add_argument('--source', default='sae')
    parser.add_argument('--top-intruders', type=int, default=5)
    parser.add_argument('--doc-active-k', type=int, default=96)
    parser.add_argument('--query-active-k', type=int, default=96)
    parser.add_argument('--max-df-ratio', type=float, default=0.12)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--skip-df-cap',
        action='store_true',
        help='Skip full-corpus doc DF scan and report DF-cap fields as null.',
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[stage_d_atom_probe] {message}', flush=True)


def parse_spec(raw: str) -> tuple[str, str]:
    parts = raw.split('=', 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f'invalid spec: {raw!r}')
    return parts[0], parts[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_rankings(raw_paths: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for raw in raw_paths.split(','):
        raw = raw.strip()
        if not raw:
            continue
        path = Path(raw)
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                output[str(row['query_id'])] = row
    return output


def ranking_pairs(row: dict[str, Any] | None, source: str) -> list[tuple[str, float]]:
    if not row:
        return []
    pairs = []
    for item in row.get(source) or []:
        if len(item) >= 2:
            pairs.append((str(item[0]), float(item[1])))
    return pairs


def ranking_ids(row: dict[str, Any] | None, source: str, *, top_k: int) -> list[str]:
    return [doc_id for doc_id, _score in ranking_pairs(row, source)[:top_k]]


def first_positive(
    pairs: Sequence[tuple[str, float]],
    relevant: set[str],
) -> tuple[int | None, str | None, float | None]:
    for rank, (doc_id, score) in enumerate(pairs, start=1):
        if doc_id in relevant:
            return rank, doc_id, score
    return None, None, None


def infer_dataset(query_id: str) -> str:
    parts = query_id.split(':')
    if len(parts) >= 2 and parts[0] == 'beir15':
        return parts[1]
    raise ValueError(f'cannot infer dataset from query id: {query_id}')


def taxonomy_query_metadata(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for run in (payload.get('runs') or {}).values():
        for row in run.get('all_already_good_rows') or []:
            query_id = str(row.get('query_id') or '')
            if not query_id:
                continue
            output.setdefault(
                query_id,
                {
                    'dataset': row.get('dataset') or infer_dataset(query_id),
                    'query_id': query_id,
                },
            )
    return output


def selected_query_ids(payload: dict[str, Any], *, query_set: str) -> list[str]:
    selected: set[str] = set()
    if query_set in {'stable_lost', 'both'}:
        for item in payload.get('stable_lost_queries') or []:
            if isinstance(item, (list, tuple)) and item:
                selected.add(str(item[0]))
    if query_set in {'lost_good', 'both'}:
        for run in (payload.get('runs') or {}).values():
            for row in run.get('lost_good_rows') or []:
                if row.get('query_id'):
                    selected.add(str(row['query_id']))
    return sorted(selected)


def sparse_to_dict(vector: Any) -> dict[int, float]:
    return {
        int(index): float(value)
        for index, value in zip(
            vector.indices.detach().cpu().tolist(),
            vector.values.detach().cpu().tolist(),
        )
    }


def contribution_by_atom(
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
) -> dict[int, float]:
    return {
        atom: query_value * doc_atoms[atom]
        for atom, query_value in query_atoms.items()
        if atom in doc_atoms
    }


def jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def load_selected_embeddings(
    path: Path,
    wanted_ids: set[str],
) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if len(output) >= len(wanted_ids):
                break
            row = json.loads(line)
            row_id = str(row['id'])
            if row_id not in wanted_ids:
                continue
            embedding = row.get('embedding')
            if embedding:
                output[row_id] = torch.tensor(embedding, dtype=torch.float32)
    missing = sorted(wanted_ids - set(output))
    if missing:
        raise ValueError(f'missing embeddings in {path}: {missing[:10]}')
    return output


def load_qrels(path: Path, query_ids: set[str]) -> dict[str, set[str]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    return {
        query_id: {
            str(doc_id)
            for doc_id, score in payload.get(query_id, {}).items()
            if float(score) > 0.0
        }
        for query_id in query_ids
    }


def encode_sparse_dicts(
    sae: Any,
    embeddings: list[torch.Tensor],
    *,
    scoring: Any,
    batch_size: int,
    device: torch.device,
    active_k: int,
    allowed: set[int] | None = None,
) -> list[dict[int, float]]:
    from diffsae.index import encode_sparse_vectors

    if not embeddings:
        return []
    stacked = torch.stack(embeddings)
    vectors = encode_sparse_vectors(
        sae,
        stacked,
        scoring=scoring,
        mode='hard',
        batch_size=batch_size,
        device=device,
    )
    vectors = clip_sparse_vectors(vectors, active_k=active_k, allowed=allowed)
    return [sparse_to_dict(vector) for vector in vectors]


def compute_doc_df(
    *,
    retriever: Any,
    documents_path: Path,
    scoring: Any,
    batch_size: int,
    active_k: int,
    device: torch.device,
) -> tuple[Counter[int], int]:
    from diffsae.index import encode_sparse_vectors

    counts: Counter[int] = Counter()
    batch: list[torch.Tensor] = []
    docs = 0

    def flush() -> None:
        nonlocal batch
        if not batch:
            return
        vectors = encode_sparse_vectors(
            retriever.query_sae,
            torch.stack(batch),
            scoring=scoring,
            mode='hard',
            batch_size=batch_size,
            device=device,
        )
        vectors = clip_sparse_vectors(vectors, active_k=active_k)
        for vector in vectors:
            counts.update(int(index) for index in vector.indices.tolist())
        batch = []

    with documents_path.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            embedding = row.get('embedding')
            if not embedding:
                continue
            batch.append(torch.tensor(embedding, dtype=torch.float32))
            docs += 1
            if len(batch) >= batch_size:
                flush()
                if docs % (batch_size * 100) == 0:
                    log(f'doc DF {documents_path.parent.name}: docs={docs}')
    flush()
    return counts, docs


def mean(values: Sequence[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def first_rank_from_row(
    row: dict[str, Any] | None,
    relevant: set[str],
    source: str,
) -> tuple[int | None, str | None, float | None]:
    return first_positive(ranking_pairs(row, source), relevant)


def doc_summary(
    *,
    query_atoms: dict[int, float],
    raw_query_atoms: dict[int, float],
    allowed_atoms: set[int] | None,
    doc_atoms: dict[int, float] | None,
) -> dict[str, Any]:
    if doc_atoms is None:
        return {
            'active_atoms': None,
            'shared_atoms': None,
            'shared_contribution': None,
            'query_doc_atom_jaccard': None,
            'raw_removed_query_atom_contribution': None,
        }
    contrib = contribution_by_atom(query_atoms, doc_atoms)
    removed = set()
    if allowed_atoms is not None:
        removed = set(raw_query_atoms) - allowed_atoms
    raw_removed_contrib = sum(
        raw_query_atoms[atom] * doc_atoms[atom]
        for atom in removed
        if atom in doc_atoms
    )
    return {
        'active_atoms': len(doc_atoms),
        'shared_atoms': len(contrib),
        'shared_contribution': sum(contrib.values()),
        'query_doc_atom_jaccard': jaccard(set(query_atoms), set(doc_atoms)),
        'raw_removed_query_atom_contribution': raw_removed_contrib,
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# Stage-D Atom Lost-Good Probe',
        '',
        f"Queries: {payload['query_count']} ({payload['query_set']})",
        '',
        '| checkpoint | queries | positive contrib mean | D0-positive contrib mean | top intruder contrib mean | positive/intruder margin | query DF-filtered atoms mean |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['summary_by_checkpoint'].items():
        lines.append(
            '| {name} | {queries} | {pos} | {base_pos} | {intruder} | {margin} | {filtered} |'.format(
                name=name,
                queries=row['queries'],
                pos='' if row['positive_contribution_mean'] is None else f"{row['positive_contribution_mean']:.6f}",
                base_pos='' if row['d0_positive_contribution_mean'] is None else f"{row['d0_positive_contribution_mean']:.6f}",
                intruder='' if row['top_intruder_contribution_mean'] is None else f"{row['top_intruder_contribution_mean']:.6f}",
                margin='' if row['positive_intruder_margin_mean'] is None else f"{row['positive_intruder_margin_mean']:.6f}",
                filtered='' if row['query_df_filtered_atoms_mean'] is None else f"{row['query_df_filtered_atoms_mean']:.2f}",
            ),
        )
    lines.append('')
    lines.append('## Worst Margins')
    lines.append('')
    lines.append('| checkpoint | query | positive rank | positive contribution | top intruder rank | top intruder contribution | margin |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for row in payload['worst_margins'][:20]:
        lines.append(
            '| {checkpoint} | {query_id} | {positive_rank} | {positive_contribution:.6f} | {intruder_rank} | {intruder_contribution:.6f} | {margin:.6f} |'.format(
                checkpoint=row['checkpoint'],
                query_id=row['query_id'],
                positive_rank=row.get('positive_rank') or 0,
                positive_contribution=float(row.get('positive_contribution') or 0.0),
                intruder_rank=row.get('top_intruder_rank') or 0,
                intruder_contribution=float(row.get('top_intruder_contribution') or 0.0),
                margin=float(row.get('positive_intruder_margin') or 0.0),
            ),
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    taxonomy = json.loads(args.taxonomy.read_text(encoding='utf-8'))
    query_ids = selected_query_ids(taxonomy, query_set=args.query_set)
    if args.query_limit > 0:
        query_ids = query_ids[:args.query_limit]
    query_set = set(query_ids)
    metadata = taxonomy_query_metadata(taxonomy)
    checkpoints = dict(parse_spec(raw) for raw in args.checkpoint)
    rankings = {
        name: load_rankings(paths)
        for name, paths in (parse_spec(raw) for raw in args.rankings)
    }
    if 'D0' not in checkpoints:
        raise ValueError('include --checkpoint D0=...')
    if not query_ids:
        raise ValueError('no query ids selected from taxonomy')

    datasets: dict[str, set[str]] = defaultdict(set)
    for query_id in query_ids:
        dataset = str(metadata.get(query_id, {}).get('dataset') or infer_dataset(query_id))
        datasets[dataset].add(query_id)

    relevant_by_query: dict[str, set[str]] = {}
    for dataset, ids in datasets.items():
        relevant_by_query.update(
            load_qrels(args.heldout_corpus_root / dataset / 'quality_qrels.json', ids),
        )
    for name, by_query in rankings.items():
        for query_id in query_ids:
            row = by_query.get(query_id)
            if row and row.get('relevant'):
                relevant_by_query[query_id] = {str(doc_id) for doc_id in row['relevant']}

    docs_by_dataset: dict[str, set[str]] = defaultdict(set)
    ranking_facts: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for name, by_query in rankings.items():
        for query_id in query_ids:
            relevant = relevant_by_query.get(query_id) or set()
            row = by_query.get(query_id)
            pairs = ranking_pairs(row, args.source)
            rank, doc_id, score = first_positive(pairs, relevant)
            intruders = []
            for intruder_rank, (intruder_doc, intruder_score) in enumerate(pairs, start=1):
                if intruder_doc in relevant:
                    continue
                if score is not None and intruder_score <= score:
                    break
                intruders.append(
                    {
                        'doc_id': intruder_doc,
                        'rank': intruder_rank,
                        'score': intruder_score,
                    },
                )
                if len(intruders) >= args.top_intruders:
                    break
            window_101_150 = [
                {'doc_id': doc, 'rank': rank_index, 'score': pair_score}
                for rank_index, (doc, pair_score) in enumerate(pairs, start=1)
                if 101 <= rank_index <= 150 and doc not in relevant
            ][: args.top_intruders]
            dataset = str(metadata.get(query_id, {}).get('dataset') or infer_dataset(query_id))
            if doc_id:
                docs_by_dataset[dataset].add(doc_id)
            for item in intruders + window_101_150:
                docs_by_dataset[dataset].add(str(item['doc_id']))
            d0_row = rankings.get('D0', {}).get(query_id)
            d0_rank, d0_doc, d0_score = first_rank_from_row(d0_row, relevant, args.source)
            if d0_doc:
                docs_by_dataset[dataset].add(d0_doc)
            ranking_facts[name][query_id] = {
                'd0_positive_doc_id': d0_doc,
                'd0_positive_rank': d0_rank,
                'd0_positive_score': d0_score,
                'positive_doc_id': doc_id,
                'positive_rank': rank,
                'positive_score': score,
                'top_intruders_above_positive': intruders,
                'window_101_150_intruders': window_101_150,
            }

    query_embeddings_by_dataset: dict[str, dict[str, torch.Tensor]] = {}
    doc_embeddings_by_dataset: dict[str, dict[str, torch.Tensor]] = {}
    for dataset, ids in datasets.items():
        root = args.heldout_corpus_root / dataset
        query_embeddings_by_dataset[dataset] = load_selected_embeddings(
            root / 'queries.jsonl',
            ids,
        )
        doc_embeddings_by_dataset[dataset] = load_selected_embeddings(
            root / 'documents.jsonl',
            docs_by_dataset[dataset],
        )

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    rows = []
    from diffsae import SparseDotConfig

    for checkpoint_name, checkpoint_path in checkpoints.items():
        log(f'loading checkpoint {checkpoint_name}: {checkpoint_path}')
        retriever = load_retriever(Path(checkpoint_path), device=device)
        scoring = SparseDotConfig(normalize=True, score_scale=20.0)
        allowed_by_dataset: dict[str, set[int] | None] = {}
        doc_count_by_dataset: dict[str, int | None] = {}
        if args.skip_df_cap or args.max_df_ratio >= 1.0:
            for dataset in datasets:
                allowed_by_dataset[dataset] = None
                doc_count_by_dataset[dataset] = None
        else:
            for dataset in datasets:
                log(f'computing doc DF checkpoint={checkpoint_name} dataset={dataset}')
                df, doc_count = compute_doc_df(
                    retriever=retriever,
                    documents_path=args.heldout_corpus_root / dataset / 'documents.jsonl',
                    scoring=scoring,
                    batch_size=args.batch_size,
                    active_k=args.doc_active_k,
                    device=device,
                )
                max_df = int(args.max_df_ratio * max(1, doc_count))
                allowed_by_dataset[dataset] = {
                    atom for atom, count in df.items()
                    if count <= max_df
                }
                doc_count_by_dataset[dataset] = doc_count

        query_atoms_by_id: dict[str, dict[int, float]] = {}
        raw_query_atoms_by_id: dict[str, dict[int, float]] = {}
        doc_atoms_by_id: dict[str, dict[int, float]] = {}
        for dataset, ids in datasets.items():
            ordered_queries = sorted(ids)
            raw_query_dicts = encode_sparse_dicts(
                retriever.query_sae,
                [query_embeddings_by_dataset[dataset][query_id] for query_id in ordered_queries],
                scoring=scoring,
                batch_size=args.batch_size,
                device=device,
                active_k=args.query_active_k,
                allowed=None,
            )
            filtered_query_dicts = encode_sparse_dicts(
                retriever.query_sae,
                [query_embeddings_by_dataset[dataset][query_id] for query_id in ordered_queries],
                scoring=scoring,
                batch_size=args.batch_size,
                device=device,
                active_k=args.query_active_k,
                allowed=allowed_by_dataset[dataset],
            )
            raw_query_atoms_by_id.update(zip(ordered_queries, raw_query_dicts))
            query_atoms_by_id.update(zip(ordered_queries, filtered_query_dicts))

            ordered_docs = sorted(docs_by_dataset[dataset])
            doc_dicts = encode_sparse_dicts(
                retriever.query_sae,
                [doc_embeddings_by_dataset[dataset][doc_id] for doc_id in ordered_docs],
                scoring=scoring,
                batch_size=args.batch_size,
                device=device,
                active_k=args.doc_active_k,
                allowed=None,
            )
            doc_atoms_by_id.update(zip(ordered_docs, doc_dicts))

        for query_id in query_ids:
            dataset = str(metadata.get(query_id, {}).get('dataset') or infer_dataset(query_id))
            allowed = allowed_by_dataset[dataset]
            facts = ranking_facts.get(checkpoint_name, {}).get(query_id, {})
            query_atoms = query_atoms_by_id[query_id]
            raw_query_atoms = raw_query_atoms_by_id[query_id]
            filtered_atoms = set(raw_query_atoms) - set(query_atoms)
            positive_doc_id = facts.get('positive_doc_id')
            d0_doc_id = facts.get('d0_positive_doc_id')
            top_intruder = (facts.get('top_intruders_above_positive') or [None])[0]
            positive = doc_summary(
                query_atoms=query_atoms,
                raw_query_atoms=raw_query_atoms,
                allowed_atoms=allowed,
                doc_atoms=doc_atoms_by_id.get(positive_doc_id or ''),
            )
            d0_positive = doc_summary(
                query_atoms=query_atoms,
                raw_query_atoms=raw_query_atoms,
                allowed_atoms=allowed,
                doc_atoms=doc_atoms_by_id.get(d0_doc_id or ''),
            )
            intruder = doc_summary(
                query_atoms=query_atoms,
                raw_query_atoms=raw_query_atoms,
                allowed_atoms=allowed,
                doc_atoms=doc_atoms_by_id.get((top_intruder or {}).get('doc_id', '')),
            )
            row = {
                'checkpoint': checkpoint_name,
                'dataset': dataset,
                'doc_count_for_df': doc_count_by_dataset[dataset],
                'd0_positive_doc_id': d0_doc_id,
                'd0_positive_rank': facts.get('d0_positive_rank'),
                'd0_positive_score': facts.get('d0_positive_score'),
                'd0_positive': d0_positive,
                'max_df_ratio': args.max_df_ratio,
                'positive_doc_id': positive_doc_id,
                'positive_rank': facts.get('positive_rank'),
                'positive_score': facts.get('positive_score'),
                'positive': positive,
                'query_active_atoms': len(query_atoms),
                'query_df_filtered_atoms': len(filtered_atoms) if allowed is not None else None,
                'query_id': query_id,
                'raw_query_active_atoms': len(raw_query_atoms),
                'top_intruder_doc_id': (top_intruder or {}).get('doc_id'),
                'top_intruder_rank': (top_intruder or {}).get('rank'),
                'top_intruder_score': (top_intruder or {}).get('score'),
                'top_intruder': intruder,
                'window_101_150_intruders': facts.get('window_101_150_intruders') or [],
            }
            pos_contrib = positive.get('shared_contribution')
            intruder_contrib = intruder.get('shared_contribution')
            row['positive_intruder_margin'] = (
                None if pos_contrib is None or intruder_contrib is None
                else pos_contrib - intruder_contrib
            )
            rows.append(row)

        del retriever
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_by_checkpoint = {}
    for checkpoint_name in checkpoints:
        checkpoint_rows = [row for row in rows if row['checkpoint'] == checkpoint_name]
        summary_by_checkpoint[checkpoint_name] = {
            'queries': len(checkpoint_rows),
            'd0_positive_contribution_mean': mean(
                [row['d0_positive']['shared_contribution'] for row in checkpoint_rows],
            ),
            'positive_contribution_mean': mean(
                [row['positive']['shared_contribution'] for row in checkpoint_rows],
            ),
            'positive_intruder_margin_mean': mean(
                [row['positive_intruder_margin'] for row in checkpoint_rows],
            ),
            'query_df_filtered_atoms_mean': mean(
                [row['query_df_filtered_atoms'] for row in checkpoint_rows],
            ),
            'top_intruder_contribution_mean': mean(
                [row['top_intruder']['shared_contribution'] for row in checkpoint_rows],
            ),
        }

    worst_margins = sorted(
        [
            {
                'checkpoint': row['checkpoint'],
                'query_id': row['query_id'],
                'positive_rank': row['positive_rank'],
                'positive_contribution': row['positive']['shared_contribution'],
                'top_intruder_rank': row['top_intruder_rank'],
                'top_intruder_contribution': row['top_intruder']['shared_contribution'],
                'positive_intruder_margin': row['positive_intruder_margin'],
            }
            for row in rows
            if row.get('positive_intruder_margin') is not None
        ],
        key=lambda row: float(row['positive_intruder_margin']),
    )

    payload = {
        'checkpoints': checkpoints,
        'heldout_corpus_root': str(args.heldout_corpus_root),
        'query_count': len(query_ids),
        'query_ids': query_ids,
        'query_set': args.query_set,
        'rankings': {name: 'provided' for name in rankings},
        'rows': rows,
        'summary_by_checkpoint': summary_by_checkpoint,
        'worst_margins': worst_margins,
    }
    write_json(args.output_dir / 'stage_d_atom_lost_good_probe.json', payload)
    render_markdown(args.output_dir / 'stage_d_atom_lost_good_probe.md', payload)
    print(json.dumps(summary_by_checkpoint, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
