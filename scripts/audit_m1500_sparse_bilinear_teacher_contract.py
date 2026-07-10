#!/usr/bin/env python3
"""Build the M1500 PPLX-aligned sparse bilinear teacher contract.

M1182 contains useful qrel-aware query/document pairs, but its movement was
measured on the older M1129/M1137 posting surface.  M1500 keeps those pairs as
proposals and recomputes every score margin on the frozen M549U/PPLX native
atom surface.  M1224 action evidence is rebuilt only to annotate the proposed
pairs; it is not treated as a persisted pair-level teacher.

The final residual uses the penalty convention

    score(q, d) = anchor(q, d) - lambda * zq(q) dot zd(d)

so a pair is improved when penalty(q, negative) - penalty(q, positive) is
positive.  Target rows request positive gain.  Harm rows request no negative
gain and regularize the residual toward zero.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any
from typing import Iterable

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1224_cub_specific_atom_observability import collect_cub_examples
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA


DEFAULT_M1182_PAIRS = Path(
    'runs/m1182_atom_delta_decomposition_v1/pair_decomposition.jsonl'
)
DEFAULT_M1225_JSON = Path(
    'runs/m1225_cub_specific_atom_native_v1/'
    'm1225_cub_specific_atom_native.json'
)
DEFAULT_M1251_JSON = Path(
    'runs/m1251_query_delta_transfer_ablation_v1/'
    'm1251_query_delta_transfer_ablation.json'
)
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1500_sparse_bilinear_teacher_contract_v1'
)
DEFAULT_ANCHOR_SCHEMA = 'ii42_p1_shared15'
EXPECTED_COMPILER = 'm549u_active_locked'
EXPECTED_DENSE_DIMS = 1024
EXPECTED_NAMESPACE = 'm549u_signed_coordinate_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the PPLX-aligned M1500 pair teacher contract.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--anchor-schema', default=DEFAULT_ANCHOR_SCHEMA)
    parser.add_argument(
        '--query-atoms-root',
        type=Path,
        default=DEFAULT_QUERY_ATOMS_ROOT,
    )
    parser.add_argument('--m1182-pairs', type=Path,
                        default=DEFAULT_M1182_PAIRS)
    parser.add_argument('--m1225-json', type=Path, default=DEFAULT_M1225_JSON)
    parser.add_argument('--m1251-json', type=Path, default=DEFAULT_M1251_JSON)
    parser.add_argument('--output-root', type=Path,
                        default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--limit-pairs', type=int, default=0)
    parser.add_argument(
        '--skip-action-evidence',
        action='store_true',
        help='Skip the M1224 query-action reconstruction.',
    )

    # M1224 native reconstruction parameters.  These match the retained run.
    parser.add_argument('--fallback-scale', type=float, default=0.10)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--max-query-atoms', type=int, default=192)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected an object')
    return value


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f'{path}:{line_no}: expected an object')
            yield value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def safe_dataset(dataset: str) -> str:
    return dataset.replace('-', '_')


def raw_item_id(
    row: dict[str, Any],
    *,
    dataset: str,
    kind: str,
) -> str:
    metadata = row.get('metadata')
    if not isinstance(metadata, dict):
        metadata = {}
    metadata_key = 'raw_query_id' if kind == 'q' else 'raw_doc_id'
    raw = metadata.get(metadata_key)
    if raw is not None:
        return str(raw)
    value = str(row.get('id') or row.get('doc_id') or '')
    prefix = f'beir15:{dataset}:{kind}:'
    if value.startswith(prefix):
        return value[len(prefix):]
    return value


def atom_map(ids: Any, impacts: Any) -> dict[int, float]:
    if not isinstance(ids, list) or not isinstance(impacts, list):
        return {}
    if len(ids) != len(impacts):
        raise ValueError('atom ids and impacts have different lengths')
    return {
        int(atom_id): float(impact)
        for atom_id, impact in zip(ids, impacts, strict=True)
        if math.isfinite(float(impact)) and float(impact) != 0.0
    }


def native_atom_score(
    query_atoms: dict[int, float],
    doc_atoms: dict[int, float],
) -> float:
    """Match the existing native table scorer's exact atom-id join."""
    if len(query_atoms) > len(doc_atoms):
        query_atoms, doc_atoms = doc_atoms, query_atoms
    return sum(
        impact * doc_atoms.get(atom_id, 0.0)
        for atom_id, impact in query_atoms.items()
    )


def lineage_row(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get('metadata')
    if not isinstance(metadata, dict):
        metadata = {}
    m549u = metadata.get('m549u')
    if not isinstance(m549u, dict):
        m549u = {}
    compiler = m549u.get('compiler')
    if not isinstance(compiler, dict):
        compiler = {}
    config = compiler.get('config')
    if not isinstance(config, dict):
        config = {}
    atom_metadata = row.get('atom_metadata')
    if not isinstance(atom_metadata, dict):
        atom_metadata = {}
    return {
        'compiler': str(m549u.get('compiler_name') or ''),
        'dense_dims': int(config.get('dense_dims') or 0),
        'namespace': str(atom_metadata.get('namespace') or ''),
        'root_source': str(m549u.get('root_source') or ''),
    }


def lineage_is_canonical(lineage: dict[str, Any]) -> bool:
    return (
        lineage.get('compiler') == EXPECTED_COMPILER
        and int(lineage.get('dense_dims') or 0) == EXPECTED_DENSE_DIMS
        and lineage.get('namespace') == EXPECTED_NAMESPACE
    )


def load_query_atoms(
    path: Path,
    *,
    dataset: str,
    needed_ids: set[str],
) -> tuple[dict[str, dict[int, float]], dict[str, Any]]:
    queries: dict[str, dict[int, float]] = {}
    lineages = Counter()
    example_lineage: dict[str, Any] = {}
    for row in read_jsonl(path):
        query_id = raw_item_id(row, dataset=dataset, kind='q')
        lineage = lineage_row(row)
        key = json.dumps(lineage, sort_keys=True)
        lineages[key] += 1
        if not example_lineage:
            example_lineage = lineage
        if query_id not in needed_ids:
            continue
        impacts = row.get('atom_impacts') or row.get('atom_weights')
        queries[query_id] = atom_map(row.get('atom_ids'), impacts)
    return queries, {
        'canonical': bool(lineages) and all(
            lineage_is_canonical(json.loads(key))
            for key in lineages
        ),
        'example': example_lineage,
        'lineage_counts': dict(lineages),
        'row_count': sum(lineages.values()),
    }


def fetch_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    relation: str,
    doc_ids: set[str],
) -> tuple[dict[str, dict[int, float]], dict[str, Any]]:
    if not doc_ids:
        return {}, {'canonical': False, 'row_count': 0}
    schema_name, table_name = relation.split('.', maxsplit=1)
    rows = conn.execute(
        sql.SQL("""
            SELECT doc_id, atom_ids, atom_impacts, metadata
            FROM {}.{}
            WHERE doc_id = ANY(%s)
        """).format(
            sql.Identifier(schema_name),
            sql.Identifier(table_name),
        ),
        (list(sorted(doc_ids)),),
    ).fetchall()
    docs: dict[str, dict[int, float]] = {}
    lineages = Counter()
    example_lineage: dict[str, Any] = {}
    for doc_id, atom_ids, atom_impacts, metadata in rows:
        docs[str(doc_id)] = atom_map(atom_ids, atom_impacts)
        metadata_row = {'metadata': metadata}
        lineage = lineage_row(metadata_row)
        key = json.dumps(lineage, sort_keys=True)
        lineages[key] += 1
        if not example_lineage:
            example_lineage = lineage
    # Document-table metadata does not carry atom_metadata.  The query root
    # supplies the namespace contract, while compiler and dimensions must
    # still agree on every fetched document.
    canonical = bool(lineages) and all(
        json.loads(key).get('compiler') == EXPECTED_COMPILER
        and int(json.loads(key).get('dense_dims') or 0) == EXPECTED_DENSE_DIMS
        for key in lineages
    )
    return docs, {
        'canonical': canonical,
        'example': example_lineage,
        'lineage_counts': dict(lineages),
        'row_count': len(rows),
    }


def query_action_evidence(example: dict[str, Any]) -> dict[str, Any]:
    target_actions = []
    harm_actions = []
    target_atoms: set[int] = set()
    harm_atoms: set[int] = set()
    signed_delta: dict[int, float] = defaultdict(float)
    for action, rows in example.get('query_delta_rows', {}).items():
        action_has_target = False
        action_has_harm = False
        for row in rows:
            atom_id = int(row['atom_id'])
            delta = float(row.get('delta') or 0.0)
            signed_delta[atom_id] += delta
            if row.get('label') == 'positive_cub_target':
                target_atoms.add(atom_id)
                action_has_target = True
            elif row.get('label') == 'negative_cub_harm':
                harm_atoms.add(atom_id)
                action_has_harm = True
        if action_has_target:
            target_actions.append(str(action))
        if action_has_harm:
            harm_actions.append(str(action))
    return {
        'cub_harm_action_count': len(harm_actions),
        'cub_harm_atom_count': len(harm_atoms),
        'cub_target_action_count': len(target_actions),
        'cub_target_atom_count': len(target_atoms),
        'signed_sum_atom_count': len(signed_delta),
        'signed_sum_l1': sum(abs(value) for value in signed_delta.values()),
        'winner': str(example.get('winner') or ''),
    }


def rebuild_action_evidence(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    datasets: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    evidence = {}
    for dataset in datasets:
        payload = collect_cub_examples(conn, args=args, dataset=dataset)
        for example in payload['examples']:
            key = (dataset, str(example['query_id']))
            evidence[key] = query_action_evidence(example)
    return evidence


def role_for_source(source: str) -> str:
    if source == 'rank_teacher_positive':
        return 'target_gain'
    if source == 'harm_penalty':
        return 'harm_nondegrade'
    raise ValueError(f'unsupported M1182 source: {source}')


def annotate_pair(
    row: dict[str, Any],
    *,
    query_atoms: dict[int, float],
    pos_atoms: dict[int, float],
    neg_atoms: dict[int, float],
    action_evidence: dict[str, Any] | None,
) -> dict[str, Any]:
    pos_score = native_atom_score(query_atoms, pos_atoms)
    neg_score = native_atom_score(query_atoms, neg_atoms)
    anchor_margin = pos_score - neg_score
    role = role_for_source(str(row['source']))
    out = {
        'action_evidence': action_evidence,
        'anchor_margin': anchor_margin,
        'anchor_neg_score': neg_score,
        'anchor_pair_correct': anchor_margin > 0.0,
        'anchor_pos_score': pos_score,
        'dataset': str(row['dataset']),
        'minimum_gain_to_correct': max(0.0, -anchor_margin + 1.0e-8),
        'neg_doc_id': str(row['neg_doc_id']),
        'neg_qrel': float(row['neg_qrel']),
        'old_aligned_raw_delta': bool(row['aligned_raw_delta']),
        'old_joint_delta': float(row['joint_delta']),
        'old_movement': int(row['movement']),
        'pair_weight_raw': float(row['weight']),
        'pos_doc_id': str(row['pos_doc_id']),
        'pos_qrel': float(row['pos_qrel']),
        'qrel_gap': float(row['qrel_gap']),
        'query_id': str(row['query_id']),
        'residual_constraint': (
            'positive_pair_gain' if role == 'target_gain'
            else 'nonnegative_pair_gain_with_zero_energy_prior'
        ),
        'residual_pair_gain_formula': 'penalty_neg - penalty_pos',
        'role': role,
        'source': str(row['source']),
    }
    return out


def normalize_query_weights(rows: list[dict[str, Any]]) -> None:
    totals: dict[tuple[str, str, str], float] = defaultdict(float)
    for row in rows:
        key = (row['dataset'], row['query_id'], row['role'])
        totals[key] += max(float(row['pair_weight_raw']), 0.0)
    for row in rows:
        key = (row['dataset'], row['query_id'], row['role'])
        total = totals[key]
        row['pair_weight_query_normalized'] = (
            float(row['pair_weight_raw']) / total if total > 0.0 else 0.0
        )


def mean(values: Iterable[float]) -> float:
    rows = list(values)
    return sum(rows) / len(rows) if rows else 0.0


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    action_rows = [row for row in rows if row['action_evidence'] is not None]
    return {
        'action_evidence_pair_coverage': len(action_rows) / len(rows)
        if rows else 0.0,
        'anchor_pair_accuracy': mean(
            float(row['anchor_pair_correct']) for row in rows
        ),
        'mean_anchor_margin': mean(float(row['anchor_margin']) for row in rows),
        'mean_minimum_gain_to_correct': mean(
            float(row['minimum_gain_to_correct']) for row in rows
        ),
        'misordered_pair_count': sum(
            not bool(row['anchor_pair_correct']) for row in rows
        ),
        'pair_count': len(rows),
        'query_count': len({row['query_id'] for row in rows}),
    }


def summarize_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_role[str(row['role'])].append(row)
        by_dataset[str(row['dataset'])].append(row)
    return {
        'all': summarize_group(rows),
        'by_dataset': {
            dataset: summarize_group(group)
            for dataset, group in sorted(by_dataset.items())
        },
        'by_role': {
            role: summarize_group(group)
            for role, group in sorted(by_role.items())
        },
        'doc_count': len({
            doc_id
            for row in rows
            for doc_id in (row['pos_doc_id'], row['neg_doc_id'])
        }),
        'query_count': len({
            (row['dataset'], row['query_id']) for row in rows
        }),
    }


def source_result(payload: dict[str, Any], variant: str) -> dict[str, Any]:
    surface = payload.get('surface')
    if not isinstance(surface, dict):
        return {}
    sources = surface.get('sources')
    if not isinstance(sources, dict):
        return {}
    value = sources.get(variant)
    return value if isinstance(value, dict) else {}


def external_evidence(
    m1225: dict[str, Any],
    m1251: dict[str, Any],
) -> dict[str, Any]:
    return {
        'm1225': {
            'pair_rows_persisted': False,
            'role': 'query-atom CUB target/harm corroboration',
            'selected_result': source_result(
                m1225,
                'm1225_cub_source_abs_top8_s1',
            ),
        },
        'm1251': {
            'pair_rows_persisted': False,
            'role': 'query-time signed-sum action corroboration',
            'selected_result': source_result(
                m1251,
                'm1251_signed_sum_s1',
            ),
        },
    }


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload['pair_summary']
    lines = [
        '# M1500 PPLX-Aligned Sparse Bilinear Teacher Contract',
        '',
        'M1182 pairs are retained only as q-doc proposals. Every margin below',
        'was recomputed with the frozen M549U/PPLX native atom scorer.',
        '',
        f'- Gate: `{payload["gate"]["decision"]}`',
        f'- Pair rows retained: `{summary["all"]["pair_count"]}`',
        f'- Queries: `{summary["query_count"]}`',
        f'- Documents: `{summary["doc_count"]}`',
        f'- Pair coverage: `{payload["coverage"]["pair_coverage"]:.4f}`',
        f'- Query coverage: `{payload["coverage"]["query_coverage"]:.4f}`',
        f'- Document coverage: `{payload["coverage"]["doc_coverage"]:.4f}`',
        '',
        '## Pair Roles',
        '',
        '| Role | Pairs | Queries | AnchorAcc | Misordered | MeanMargin | MeanCorrection | ActionCoverage |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for role, row in summary['by_role'].items():
        lines.append(
            f'| `{role}` | {row["pair_count"]} | {row["query_count"]} | '
            f'{row["anchor_pair_accuracy"]:.4f} | '
            f'{row["misordered_pair_count"]} | '
            f'{row["mean_anchor_margin"]:.6f} | '
            f'{row["mean_minimum_gain_to_correct"]:.6f} | '
            f'{row["action_evidence_pair_coverage"]:.4f} |'
        )
    lines.extend([
        '',
        '## Dataset Coverage',
        '',
        '| Dataset | Pairs | Queries | AnchorAcc | Misordered | MeanMargin | ActionCoverage |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in summary['by_dataset'].items():
        lines.append(
            f'| `{dataset}` | {row["pair_count"]} | '
            f'{row["query_count"]} | {row["anchor_pair_accuracy"]:.4f} | '
            f'{row["misordered_pair_count"]} | '
            f'{row["mean_anchor_margin"]:.6f} | '
            f'{row["action_evidence_pair_coverage"]:.4f} |'
        )
    lines.extend([
        '',
        '## Contract',
        '',
        'The residual dot is a penalty. For every pair:',
        '',
        '```text',
        'pair_gain = penalty(q, negative) - penalty(q, positive)',
        '```',
        '',
        '- `target_gain` rows optimize positive pair gain.',
        '- `harm_nondegrade` rows forbid negative pair gain and regularize',
        '  residual energy toward zero.',
        '- M1225/M1251 are action-level corroboration, not pair labels.',
        '- Old M1182 score magnitudes are not regression targets.',
        '',
        '## Gate Checks',
        '',
    ])
    for name, row in payload['gate']['checks'].items():
        lines.append(
            f'- `{name}`: `{row["passed"]}` - {row["detail"]}'
        )
    lines.extend([
        '',
        '## Decision',
        '',
        payload['gate']['rationale'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def build_gate(
    *,
    coverage: dict[str, float],
    lineage_ok: bool,
    pair_summary: dict[str, Any],
    action_evidence_required: bool,
) -> dict[str, Any]:
    target = pair_summary['by_role'].get('target_gain', {})
    harm = pair_summary['by_role'].get('harm_nondegrade', {})
    action_coverage = float(
        pair_summary['all']['action_evidence_pair_coverage']
    )
    checks = {
        'canonical_pplx_lineage': {
            'passed': lineage_ok,
            'detail': 'all query/doc anchor rows use M549U/PPLX-1024',
        },
        'pair_coverage': {
            'passed': coverage['pair_coverage'] >= 0.95,
            'detail': f'{coverage["pair_coverage"]:.4f} >= 0.95',
        },
        'query_coverage': {
            'passed': coverage['query_coverage'] >= 0.95,
            'detail': f'{coverage["query_coverage"]:.4f} >= 0.95',
        },
        'document_coverage': {
            'passed': coverage['doc_coverage'] >= 0.95,
            'detail': f'{coverage["doc_coverage"]:.4f} >= 0.95',
        },
        'target_and_harm_present': {
            'passed': bool(target.get('pair_count')) and bool(
                harm.get('pair_count')
            ),
            'detail': (
                f'target={target.get("pair_count", 0)}, '
                f'harm={harm.get("pair_count", 0)}'
            ),
        },
        'target_headroom_present': {
            'passed': int(target.get('misordered_pair_count') or 0) > 0,
            'detail': (
                f'misordered target pairs='
                f'{target.get("misordered_pair_count", 0)}'
            ),
        },
        'action_evidence_linkage': {
            'passed': (
                not action_evidence_required or action_coverage >= 0.90
            ),
            'detail': f'{action_coverage:.4f} >= 0.90 when required',
        },
    }
    passed = all(bool(row['passed']) for row in checks.values())
    return {
        'checks': checks,
        'decision': 'proceed_to_m1501' if passed else 'stop_before_m1501',
        'passed': passed,
        'rationale': (
            'The pair teacher is lineage-safe and has measurable PPLX anchor '
            'headroom. Proceed to the free-factor capacity gate.'
            if passed else
            'The pair teacher is not yet a valid PPLX-aligned training '
            'surface. Do not start factorization or text training.'
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    source_pairs = list(read_jsonl(args.m1182_pairs))
    requested = set(parse_csv(args.datasets))
    if requested:
        source_pairs = [
            row for row in source_pairs
            if str(row['dataset']) in requested
        ]
    if args.limit_pairs > 0:
        source_pairs = source_pairs[:args.limit_pairs]
    datasets = sorted({str(row['dataset']) for row in source_pairs})
    if not source_pairs:
        raise ValueError('no M1182 pairs selected')

    needed_queries = {
        (str(row['dataset']), str(row['query_id']))
        for row in source_pairs
    }
    needed_docs = {
        (str(row['dataset']), str(doc_id))
        for row in source_pairs
        for doc_id in (row['pos_doc_id'], row['neg_doc_id'])
    }
    annotated: list[dict[str, Any]] = []
    lineage: dict[str, Any] = {}
    missing_queries: set[tuple[str, str]] = set()
    missing_docs: set[tuple[str, str]] = set()
    action_evidence: dict[tuple[str, str], dict[str, Any]] = {}

    with psycopg.connect(args.dsn) as conn:
        if not args.skip_action_evidence:
            action_evidence = rebuild_action_evidence(
                conn,
                args=args,
                datasets=datasets,
            )
        for dataset in datasets:
            dataset_pairs = [
                row for row in source_pairs
                if str(row['dataset']) == dataset
            ]
            query_ids = {
                str(row['query_id']) for row in dataset_pairs
            }
            doc_ids = {
                str(doc_id)
                for row in dataset_pairs
                for doc_id in (row['pos_doc_id'], row['neg_doc_id'])
            }
            query_path = (
                args.query_atoms_root / dataset / 'queries.p1_atoms.jsonl'
            )
            queries, query_lineage = load_query_atoms(
                query_path,
                dataset=dataset,
                needed_ids=query_ids,
            )
            relation = (
                f'{args.anchor_schema}.'
                f'{safe_dataset(dataset)}_p1_a000_atoms'
            )
            docs, doc_lineage = fetch_doc_atoms(
                conn,
                relation=relation,
                doc_ids=doc_ids,
            )
            lineage[dataset] = {
                'doc_relation': relation,
                'documents': doc_lineage,
                'queries': query_lineage,
                'query_path': str(query_path),
            }
            for pair in dataset_pairs:
                query_id = str(pair['query_id'])
                pos_id = str(pair['pos_doc_id'])
                neg_id = str(pair['neg_doc_id'])
                if query_id not in queries:
                    missing_queries.add((dataset, query_id))
                    continue
                if pos_id not in docs:
                    missing_docs.add((dataset, pos_id))
                    continue
                if neg_id not in docs:
                    missing_docs.add((dataset, neg_id))
                    continue
                annotated.append(
                    annotate_pair(
                        pair,
                        query_atoms=queries[query_id],
                        pos_atoms=docs[pos_id],
                        neg_atoms=docs[neg_id],
                        action_evidence=action_evidence.get(
                            (dataset, query_id)
                        ),
                    ),
                )

    normalize_query_weights(annotated)
    pair_summary = summarize_pairs(annotated)
    source_pair_keys = {
        (
            str(row['dataset']),
            str(row['query_id']),
            str(row['pos_doc_id']),
            str(row['neg_doc_id']),
        )
        for row in source_pairs
    }
    annotated_pair_keys = {
        (
            row['dataset'],
            row['query_id'],
            row['pos_doc_id'],
            row['neg_doc_id'],
        )
        for row in annotated
    }
    covered_queries = {
        (row['dataset'], row['query_id']) for row in annotated
    }
    covered_docs = {
        (row['dataset'], doc_id)
        for row in annotated
        for doc_id in (row['pos_doc_id'], row['neg_doc_id'])
    }
    coverage = {
        'doc_coverage': len(covered_docs) / len(needed_docs),
        'pair_coverage': len(annotated_pair_keys) / len(source_pair_keys),
        'query_coverage': len(covered_queries) / len(needed_queries),
    }
    lineage_ok = all(
        bool(row['queries']['canonical'])
        and bool(row['documents']['canonical'])
        for row in lineage.values()
    )
    gate = build_gate(
        coverage=coverage,
        lineage_ok=lineage_ok,
        pair_summary=pair_summary,
        action_evidence_required=not args.skip_action_evidence,
    )

    output_json = args.output_root / 'm1500_teacher_contract.json'
    output_md = args.output_root / 'm1500_teacher_contract.md'
    output_pairs = args.output_root / 'teacher_pairs.jsonl'
    payload = {
        'contract': {
            'anchor': 'M549U/PPLX-1024 native atom score',
            'harm_constraint': (
                'pair_gain >= 0 with zero residual-energy prior'
            ),
            'pair_gain': 'penalty_neg - penalty_pos',
            'score': 'anchor_score - lambda * sparse_zq_dot_sparse_zd',
            'target_constraint': 'maximize positive pair_gain',
        },
        'coverage': coverage,
        'created_at_unix': time.time(),
        'datasets': datasets,
        'elapsed_seconds': time.monotonic() - started,
        'external_evidence': external_evidence(
            read_json(args.m1225_json),
            read_json(args.m1251_json),
        ),
        'gate': gate,
        'lineage': lineage,
        'missing': {
            'documents': [list(key) for key in sorted(missing_docs)],
            'queries': [list(key) for key in sorted(missing_queries)],
        },
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
            'teacher_pairs': str(output_pairs),
        },
        'pair_summary': pair_summary,
        'schema': 'm1500_sparse_bilinear_teacher_contract_v1',
        'source': {
            'm1182_pairs': str(args.m1182_pairs),
            'm1225_json': str(args.m1225_json),
            'm1251_json': str(args.m1251_json),
            'old_absolute_score_is_target': False,
        },
    }
    write_jsonl(output_pairs, annotated)
    write_json(output_json, payload)
    render_markdown(output_md, payload)
    return payload


def main() -> None:
    payload = run(parse_args())
    print(json.dumps({
        'decision': payload['gate']['decision'],
        'output': payload['outputs']['json'],
        'pair_count': payload['pair_summary']['all']['pair_count'],
    }, sort_keys=True))


if __name__ == '__main__':
    main()
