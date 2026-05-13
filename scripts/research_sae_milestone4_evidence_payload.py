#!/usr/bin/env python3

from __future__ import annotations

import argparse
import struct
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from research_sae_bm25_sae_matrix_report import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
)
from research_sae_common import write_json
from research_sae_milestone2_deep_fusion import (
    SAE_PREFIX,
    TOKEN_PREFIX,
    AtomRows,
    QueryAtoms,
    Ranking,
    Rankings,
    atom_source,
    base_query_atoms,
    build_base_atom_rows,
    build_postings,
    evaluate_run,
    mean,
)
from research_sae_milestone2_followup_experiments import format_float
from research_sae_phase5_gap_exploration import DatasetBundle, load_bundle, metrics_row
from research_sae_pre_sql_unified_exploration import (
    estimate_taus,
    postings_to_impacts,
)


MAGIC = b'EATMH001'
QUERY_MAGIC = b'EATMQ001'
VERSION = 1
DEFAULT_OUTPUT_DIR = Path('results') / 'sae' / 'milestone4' / 'evidence-payload'


@dataclass(frozen=True)
class EvidencePayload:
    doc_ids: list[str]
    atoms: list[str]
    sources: list[int]
    doc_starts: list[int]
    doc_atom_ids: list[int]
    doc_impacts: list[float]
    head_starts: list[int]
    head_doc_ords: list[int]
    head_impacts: list[float]
    head_size: int

    @property
    def atom_to_ord(self) -> dict[str, int]:
        return {
            atom: index
            for index, atom in enumerate(self.atoms)
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as handle:
            handle.write(MAGIC)
            write_u32(handle, VERSION)
            write_u32(handle, self.head_size)
            write_u32(handle, len(self.doc_ids))
            write_u32(handle, len(self.atoms))
            write_u32(handle, len(self.doc_atom_ids))
            write_u32(handle, len(self.head_doc_ords))
            for doc_id in self.doc_ids:
                write_string(handle, doc_id)
            for atom, source in zip(self.atoms, self.sources):
                write_u8(handle, source)
                write_string(handle, atom)
            for value in self.doc_starts:
                write_u32(handle, value)
            for atom_id, impact in zip(self.doc_atom_ids, self.doc_impacts):
                write_u32(handle, atom_id)
                write_f32(handle, impact)
            for value in self.head_starts:
                write_u32(handle, value)
            for doc_ord, impact in zip(self.head_doc_ords, self.head_impacts):
                write_u32(handle, doc_ord)
                write_f32(handle, impact)

    @classmethod
    def read(cls, path: Path) -> EvidencePayload:
        with path.open('rb') as handle:
            magic = handle.read(len(MAGIC))
            if magic != MAGIC:
                raise ValueError(f'unexpected payload magic: {magic!r}')
            version = read_u32(handle)
            if version != VERSION:
                raise ValueError(f'unsupported EATMH001 version: {version}')
            head_size = read_u32(handle)
            doc_count = read_u32(handle)
            atom_count = read_u32(handle)
            doc_pair_count = read_u32(handle)
            head_pair_count = read_u32(handle)
            doc_ids = [read_string(handle) for _ in range(doc_count)]
            sources: list[int] = []
            atoms: list[str] = []
            for _index in range(atom_count):
                sources.append(read_u8(handle))
                atoms.append(read_string(handle))
            doc_starts = [read_u32(handle) for _ in range(doc_count + 1)]
            doc_atom_ids: list[int] = []
            doc_impacts: list[float] = []
            for _index in range(doc_pair_count):
                doc_atom_ids.append(read_u32(handle))
                doc_impacts.append(read_f32(handle))
            head_starts = [read_u32(handle) for _ in range(atom_count + 1)]
            head_doc_ords: list[int] = []
            head_impacts: list[float] = []
            for _index in range(head_pair_count):
                head_doc_ords.append(read_u32(handle))
                head_impacts.append(read_f32(handle))
        return cls(
            doc_ids=doc_ids,
            atoms=atoms,
            sources=sources,
            doc_starts=doc_starts,
            doc_atom_ids=doc_atom_ids,
            doc_impacts=doc_impacts,
            head_starts=head_starts,
            head_doc_ords=head_doc_ords,
            head_impacts=head_impacts,
            head_size=head_size,
        )

    def query(
        self,
        query_atoms: QueryAtoms,
        *,
        top_k: int,
    ) -> tuple[Ranking, dict[str, float]]:
        atom_to_ord = self.atom_to_ord
        query_ord_weights = {
            atom_to_ord[atom]: float(weight)
            for atom, weight in query_atoms.items()
            if atom in atom_to_ord and weight != 0.0
        }
        started = time.perf_counter()
        candidates: set[int] = set()
        touched = 0
        for atom_ord in query_ord_weights:
            start = self.head_starts[atom_ord]
            end = self.head_starts[atom_ord + 1]
            touched += end - start
            candidates.update(self.head_doc_ords[start:end])

        scored: list[tuple[int, float]] = []
        rerank_terms = 0
        for doc_ord in candidates:
            start = self.doc_starts[doc_ord]
            end = self.doc_starts[doc_ord + 1]
            rerank_terms += end - start
            score = 0.0
            for offset in range(start, end):
                weight = query_ord_weights.get(self.doc_atom_ids[offset])
                if weight is not None:
                    score += weight * self.doc_impacts[offset]
            if score > 0.0:
                scored.append((doc_ord, score))
        scored.sort(key=lambda item: (-item[1], self.doc_ids[item[0]]))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        ranking = [
            (self.doc_ids[doc_ord], score)
            for doc_ord, score in scored[:top_k]
        ]
        return ranking, {
            'query_atoms': float(len(query_atoms)),
            'query_atom_hits': float(len(query_ord_weights)),
            'head_visits': float(len(query_ord_weights)),
            'postings_touched': float(touched),
            'candidate_docs': float(len(candidates)),
            'rerank_doc_terms': float(rerank_terms),
            'ms': elapsed_ms,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export and evaluate a unified evidence-atom head payload.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--bm25-mode',
        choices=('plain', 'field_aware'),
        default='plain',
    )
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--sae-weight', type=float, default=2.0)
    parser.add_argument('--head-sizes', default='8,16,32')
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def write_u8(handle: BinaryIO, value: int) -> None:
    handle.write(struct.pack('<B', value))


def write_u32(handle: BinaryIO, value: int) -> None:
    if value < 0 or value > 0xffffffff:
        raise ValueError(f'uint32 out of range: {value}')
    handle.write(struct.pack('<I', value))


def write_f32(handle: BinaryIO, value: float) -> None:
    handle.write(struct.pack('<f', float(value)))


def write_string(handle: BinaryIO, value: str) -> None:
    data = value.encode('utf-8')
    write_u32(handle, len(data))
    handle.write(data)


def read_u8(handle: BinaryIO) -> int:
    return struct.unpack('<B', handle.read(1))[0]


def read_u32(handle: BinaryIO) -> int:
    return struct.unpack('<I', handle.read(4))[0]


def read_f32(handle: BinaryIO) -> float:
    return struct.unpack('<f', handle.read(4))[0]


def read_string(handle: BinaryIO) -> str:
    size = read_u32(handle)
    return handle.read(size).decode('utf-8')


def parse_int_csv(value: str) -> list[int]:
    rows = [int(part.strip()) for part in value.split(',') if part.strip()]
    if not rows:
        raise ValueError('expected at least one integer')
    return rows


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((pct / 100.0) * (len(ordered) - 1))
    return ordered[min(len(ordered) - 1, max(0, index))]


def source_code(atom: str) -> int:
    if atom.startswith(TOKEN_PREFIX):
        return 1
    if atom.startswith(SAE_PREFIX):
        return 2
    return 0


def build_payload(
    *,
    rows: AtomRows,
    doc_ids: Sequence[str],
    head_size: int,
) -> EvidencePayload:
    atoms = sorted({atom for row in rows for atom in row})
    atom_to_ord = {
        atom: index
        for index, atom in enumerate(atoms)
    }
    doc_starts = [0]
    doc_atom_ids: list[int] = []
    doc_impacts: list[float] = []
    for row in rows:
        pairs = sorted(
            (atom_to_ord[atom], float(impact))
            for atom, impact in row.items()
            if impact > 0.0
        )
        for atom_ord, impact in pairs:
            doc_atom_ids.append(atom_ord)
            doc_impacts.append(impact)
        doc_starts.append(len(doc_atom_ids))

    postings, _stats = build_postings(rows)
    head_by_atom: dict[int, list[tuple[int, float]]] = {}
    for atom, posting_rows in postings.items():
        atom_ord = atom_to_ord[atom]
        rows_for_atom = sorted(
            posting_rows,
            key=lambda item: (-item[1], doc_ids[item[0]]),
        )[:head_size]
        head_by_atom[atom_ord] = [
            (int(doc_ord), float(impact))
            for doc_ord, impact in rows_for_atom
        ]

    head_starts = [0]
    head_doc_ords: list[int] = []
    head_impacts: list[float] = []
    for atom_ord in range(len(atoms)):
        for doc_ord, impact in head_by_atom.get(atom_ord, []):
            head_doc_ords.append(doc_ord)
            head_impacts.append(impact)
        head_starts.append(len(head_doc_ords))

    return EvidencePayload(
        doc_ids=list(doc_ids),
        atoms=atoms,
        sources=[source_code(atom) for atom in atoms],
        doc_starts=doc_starts,
        doc_atom_ids=doc_atom_ids,
        doc_impacts=doc_impacts,
        head_starts=head_starts,
        head_doc_ords=head_doc_ords,
        head_impacts=head_impacts,
        head_size=head_size,
    )


def run_payload_queries(
    *,
    bundle: DatasetBundle,
    payload: EvidencePayload,
    top_k: int,
) -> tuple[Rankings, dict[str, float], dict[str, Any]]:
    rankings: Rankings = {}
    counters: dict[str, list[float]] = defaultdict(list)
    for query in bundle.queries:
        ranking, query_counters = payload.query(
            base_query_atoms(bundle, query),
            top_k=top_k,
        )
        rankings[query.record_id] = ranking
        for key, value in query_counters.items():
            counters[key].append(value)
    performance: dict[str, float] = {
        f'mean_{key}': mean(values)
        for key, values in sorted(counters.items())
    }
    performance.update({
        f'p95_{key}': percentile(values, 95.0)
        for key, values in sorted(counters.items())
    })
    profile = {
        'queries': len(bundle.queries),
    }
    return rankings, performance, profile


def reference_head_rankings(
    *,
    bundle: DatasetBundle,
    rows: AtomRows,
    head_size: int,
    top_k: int,
) -> Rankings:
    postings, _stats = build_postings(rows)
    heads = {
        atom: sorted(
            posting_rows,
            key=lambda item: (-item[1], bundle.doc_ids[item[0]]),
        )[:head_size]
        for atom, posting_rows in postings.items()
    }
    rankings: Rankings = {}
    for query in bundle.queries:
        query_atoms = base_query_atoms(bundle, query)
        candidates: set[int] = set()
        for atom in query_atoms:
            candidates.update(doc_index for doc_index, _impact in heads.get(atom, []))
        ranking: Ranking = []
        for doc_index in candidates:
            row = rows[doc_index]
            score = sum(
                query_weight * row.get(atom, 0.0)
                for atom, query_weight in query_atoms.items()
            )
            if score > 0.0:
                ranking.append((bundle.doc_ids[doc_index], score))
        ranking.sort(key=lambda item: (-item[1], item[0]))
        rankings[query.record_id] = ranking[:top_k]
    return rankings


def limit_bundle_queries(bundle: DatasetBundle, max_queries: int) -> DatasetBundle:
    if max_queries <= 0 or max_queries >= len(bundle.queries):
        return bundle
    queries = bundle.queries[:max_queries]
    query_ids = {query.record_id for query in queries}
    query_latents = [
        latent for latent in bundle.query_latents
        if latent.record_id in query_ids
    ]
    return replace(
        bundle,
        queries=queries,
        query_latents=query_latents,
        quality_qrels={
            query_id: qrels
            for query_id, qrels in bundle.quality_qrels.items()
            if query_id in query_ids
        },
        query_vectors={
            query_id: vector
            for query_id, vector in bundle.query_vectors.items()
            if query_id in query_ids
        },
        query_latents_by_id={
            query_id: latent
            for query_id, latent in bundle.query_latents_by_id.items()
            if query_id in query_ids
        },
    )


def ranking_doc_ids(rankings: Rankings, query_id: str) -> list[str]:
    return [doc_id for doc_id, _score in rankings.get(query_id, [])]


def parity_stats(*, payload_rankings: Rankings, reference_rankings: Rankings) -> dict[str, Any]:
    query_ids = sorted(reference_rankings)
    exact = 0
    max_score_delta = 0.0
    for query_id in query_ids:
        payload_rows = payload_rankings.get(query_id, [])
        reference_rows = reference_rankings.get(query_id, [])
        if ranking_doc_ids(payload_rankings, query_id) == ranking_doc_ids(
            reference_rankings,
            query_id,
        ):
            exact += 1
        for (_payload_doc, payload_score), (_ref_doc, ref_score) in zip(
            payload_rows,
            reference_rows,
        ):
            max_score_delta = max(max_score_delta, abs(payload_score - ref_score))
    return {
        'queries': len(query_ids),
        'exact_doc_order_queries': exact,
        'exact_doc_order_ratio': exact / max(1, len(query_ids)),
        'max_score_delta': max_score_delta,
    }


def payload_summary(payload: EvidencePayload, payload_path: Path) -> dict[str, Any]:
    source_counts: dict[str, int] = defaultdict(int)
    for atom in payload.atoms:
        source_counts[atom_source(atom)] += 1
    return {
        'path': str(payload_path),
        'bytes': payload_path.stat().st_size,
        'docs': len(payload.doc_ids),
        'atoms': len(payload.atoms),
        'head_size': payload.head_size,
        'doc_pairs': len(payload.doc_atom_ids),
        'head_pairs': len(payload.head_doc_ords),
        'source_atoms': dict(source_counts),
    }


def write_query_file(
    *,
    path: Path,
    payload: EvidencePayload,
    bundle: DatasetBundle,
    top_k: int,
) -> None:
    atom_to_ord = payload.atom_to_ord
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        handle.write(QUERY_MAGIC)
        write_u32(handle, VERSION)
        write_u32(handle, top_k)
        write_u32(handle, len(bundle.queries))
        for query in bundle.queries:
            query_atoms = base_query_atoms(bundle, query)
            terms = sorted(
                (
                    atom_to_ord[atom],
                    float(weight),
                )
                for atom, weight in query_atoms.items()
                if atom in atom_to_ord and weight != 0.0
            )
            ranking, _counters = payload.query(query_atoms, top_k=top_k)
            doc_ord_by_id = {
                doc_id: doc_ord
                for doc_ord, doc_id in enumerate(payload.doc_ids)
            }
            expected = [
                (doc_ord_by_id[doc_id], float(score))
                for doc_id, score in ranking
            ]
            write_string(handle, query.record_id)
            write_u32(handle, len(terms))
            write_u32(handle, len(expected))
            for atom_ord, weight in terms:
                write_u32(handle, atom_ord)
                write_f32(handle, weight)
            for doc_ord, score in expected:
                write_u32(handle, doc_ord)
                write_f32(handle, score)


def build_rows_for_dataset(dataset: str, args: argparse.Namespace) -> tuple[Any, AtomRows, dict[str, Any]]:
    bundle = load_bundle(dataset, args)
    bm25_impacts = postings_to_impacts(
        bundle.bm25_postings,
        source='bm25',
        doc_count=len(bundle.documents),
    )
    sae_impacts = postings_to_impacts(
        bundle.sae_postings,
        source='sae',
        doc_count=len(bundle.documents),
    )
    taus = estimate_taus(
        bundle=bundle,
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        top_k=args.top_k,
    )
    rows = build_base_atom_rows(
        bm25_impacts=bm25_impacts,
        sae_impacts=sae_impacts,
        bm25_scale=args.bm25_weight / max(1.0e-9, taus['bm25']),
        sae_scale=args.sae_weight / max(1.0e-9, taus['sae']),
    )
    return bundle, rows, {'taus': taus}


def run_dataset(dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    bundle, rows, config = build_rows_for_dataset(dataset, args)
    query_bundle = limit_bundle_queries(bundle, args.max_queries)
    runs: dict[str, Any] = {}
    payloads: dict[str, Any] = {}
    parity: dict[str, Any] = {}
    for head_size in parse_int_csv(args.head_sizes):
        payload = build_payload(
            rows=rows,
            doc_ids=bundle.doc_ids,
            head_size=head_size,
        )
        payload_path = dataset_dir / f'evidence_head{head_size}.bin'
        payload.write(payload_path)
        decoded = EvidencePayload.read(payload_path)
        payload_rankings, performance, profile = run_payload_queries(
            bundle=query_bundle,
            payload=decoded,
            top_k=args.top_k,
        )
        reference_rankings = reference_head_rankings(
            bundle=query_bundle,
            rows=rows,
            head_size=head_size,
            top_k=args.top_k,
        )
        parity[f'head{head_size}'] = parity_stats(
            payload_rankings=payload_rankings,
            reference_rankings=reference_rankings,
        )
        result = evaluate_run(
            bundle=query_bundle,
            rankings=payload_rankings,
            performance=performance,
            top_k=args.top_k,
        )
        runs[f'payload_head{head_size}'] = {
            'metrics': result.metrics,
            'performance': result.performance,
            'profile': profile,
        }
        payloads[f'head{head_size}'] = payload_summary(decoded, payload_path)
    return {
        'dataset': dataset,
        'config': {
            'documents': len(bundle.documents),
            'queries': len(bundle.queries),
            **config,
        },
        'runs': runs,
        'payloads': payloads,
        'parity': parity,
    }


def summarize(results: dict[str, Any]) -> dict[str, Any]:
    run_names = sorted({
        run_name
        for dataset_result in results.values()
        for run_name in dataset_result['runs']
    })
    summary: dict[str, Any] = {}
    for run_name in run_names:
        metric_values: dict[str, list[float]] = defaultdict(list)
        perf_values: dict[str, list[float]] = defaultdict(list)
        for dataset_result in results.values():
            run = dataset_result['runs'].get(run_name)
            if run is None:
                continue
            for key, value in run['metrics'].items():
                metric_values[key].append(float(value))
            for key, value in run['performance'].items():
                perf_values[key].append(float(value))
        summary[run_name] = {
            'metrics': {
                key: mean(values)
                for key, values in sorted(metric_values.items())
            },
            'performance': {
                key: mean(values)
                for key, values in sorted(perf_values.items())
            },
        }
    return summary


def summarize_payloads(results: dict[str, Any]) -> dict[str, Any]:
    names = sorted({
        payload_name
        for dataset_result in results.values()
        for payload_name in dataset_result['payloads']
    })
    output: dict[str, Any] = {}
    for name in names:
        values: dict[str, list[float]] = defaultdict(list)
        for dataset_result in results.values():
            payload = dataset_result['payloads'].get(name)
            if payload is None:
                continue
            for key, value in payload.items():
                if isinstance(value, (int, float)):
                    values[key].append(float(value))
        output[name] = {
            key: mean(rows)
            for key, rows in sorted(values.items())
        }
    return output


def render_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        '# SAE Milestone 4 Evidence Payload Results',
        '',
        '## Configuration',
        '',
        f"- `datasets`: `{payload['config']['datasets']}`",
        f"- `run_name`: `{payload['config']['run_name']}`",
        f"- `head_sizes`: `{payload['config']['head_sizes']}`",
        f"- `max_queries`: `{payload['config']['max_queries']}`",
        '',
        '## Mean Quality Matrix',
        '',
        '| Run | Recall@20 | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for run_name, row in payload['summary'].items():
        metrics = row['metrics']
        lines.append(
            f'| `{run_name}` | '
            f"{format_float(metrics.get('recall_at_20', 0.0))} | "
            f"{format_float(metrics.get('recall_at_100', 0.0))} | "
            f"{format_float(metrics.get('mrr_at_20', 0.0))} | "
            f"{format_float(metrics.get('ndcg_at_10', 0.0))} | "
            f"{format_float(metrics.get('map_at_100', 0.0))} |"
        )

    lines.extend([
        '',
        '## Mean Cost Counters',
        '',
        '| Run | Query hits | Head visits | Touched postings | Candidates | Rerank terms | Mean ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for run_name, row in payload['summary'].items():
        perf = row['performance']
        lines.append(
            f'| `{run_name}` | '
            f"{format_float(perf.get('mean_query_atom_hits', 0.0))} | "
            f"{format_float(perf.get('mean_head_visits', 0.0))} | "
            f"{format_float(perf.get('mean_postings_touched', 0.0))} | "
            f"{format_float(perf.get('mean_candidate_docs', 0.0))} | "
            f"{format_float(perf.get('mean_rerank_doc_terms', 0.0))} | "
            f"{format_float(perf.get('mean_ms', 0.0))} |"
        )

    lines.extend([
        '',
        '## Mean Payload Shape',
        '',
        '| Payload | Bytes | Atoms | Doc pairs | Head pairs |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for name, row in payload['payload_summary'].items():
        lines.append(
            f'| `{name}` | '
            f"{format_float(row.get('bytes', 0.0))} | "
            f"{format_float(row.get('atoms', 0.0))} | "
            f"{format_float(row.get('doc_pairs', 0.0))} | "
            f"{format_float(row.get('head_pairs', 0.0))} |"
        )

    lines.extend(['', '## Parity', ''])
    lines.append(
        '| Dataset | Head | Queries | Exact doc-order ratio | Max score delta |'
    )
    lines.append('| --- | --- | ---: | ---: | ---: |')
    for dataset, result in payload['results'].items():
        for head_name, row in sorted(result['parity'].items()):
            lines.append(
                f'| `{dataset}` | `{head_name}` | '
                f"{int(row.get('queries', 0))} | "
                f"{format_float(row.get('exact_doc_order_ratio', 0.0))} | "
                f"{format_float(row.get('max_score_delta', 0.0))} |"
            )
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for dataset in args.datasets:
        print(f'[{dataset}] evidence payload start', flush=True)
        results[dataset] = run_dataset(dataset, args)
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': list(args.datasets),
            'run_name': args.run_name,
            'top_k': args.top_k,
            'head_sizes': args.head_sizes,
            'max_queries': args.max_queries,
        },
        'results': results,
        'summary': summarize(results),
        'payload_summary': summarize_payloads(results),
    }
    write_json(args.output_dir / 'milestone4_evidence_payload.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    print(f'wrote milestone-4 evidence payload -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
