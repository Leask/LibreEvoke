#!/usr/bin/env python3
"""Audit protected-pair teacher coverage before another native replay.

M1302 showed that post-hoc protected set scoring recovers top95 only by losing
pair movement.  M1303 checks whether a better teacher can be constructed
upstream: keep only pair/witness target atoms that also satisfy simple
protected-head floor conditions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any

import psycopg

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1287_pair_witness_selector import collect_entries
from audit_m1287_pair_witness_selector import load_pair_doc_atoms
from audit_m1287_pair_witness_selector import top_atom_map
from audit_m700_dense_boundary_atom_admission import DEFAULT_ROWS
from audit_m700_dense_boundary_atom_admission import parse_csv
from audit_m700_dense_boundary_atom_admission import share
from build_m675_retrieval_posting_teacher import load_doc_atoms
from replay_m1301_pair_witness_set_objective_native import witness_support_by_atom
from replay_m1302_protected_set_objective_native import head_support_by_atom
from run_m674_native_bm25_rescue_sweep import DEFAULT_QUERY_ATOMS_ROOT
from run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from run_m674_native_bm25_rescue_sweep import build_eval_args
from train_m679_candidate_aware_expansion_selector import ensure_eval_compat_args


DEFAULT_OUTPUT_ROOT = Path('runs/m1303_protected_pair_teacher_v1')
POLICIES = (
    'pair_target',
    'pair_target_head_any',
    'pair_target_head_ge_tail',
    'pair_target_tail_zero',
    'pair_target_head2_tail',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1303 protected-pair teacher coverage.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--base-schema', default=DEFAULT_SHARED15_SCHEMA)
    parser.add_argument('--training-rows', type=Path, default=DEFAULT_ROWS)
    parser.add_argument(
        '--datasets',
        default='arguana,cqadupstack,fiqa,scidocs',
    )
    parser.add_argument('--query-atoms-root', type=Path,
                        default=DEFAULT_QUERY_ATOMS_ROOT)
    parser.add_argument('--output-root', type=Path,
                        default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    parser.add_argument('--preserve-top-k', type=int, default=95)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=1.0)
    parser.add_argument('--bm25-weight', type=float, default=0.0)
    parser.add_argument('--proposal-pool-size', type=int, default=96)
    parser.add_argument('--native-tail-size', type=int, default=64)
    parser.add_argument('--p1-tail-size', type=int, default=48)
    parser.add_argument('--bm25-tail-size', type=int, default=0)
    parser.add_argument('--doc-atom-head', type=int, default=48)
    parser.add_argument('--support-head', type=int, default=32)
    parser.add_argument('--max-query-atoms', type=int, default=0)
    parser.add_argument('--max-atom-candidates-per-query', type=int,
                        default=1536)
    parser.add_argument('--bm25-head-size', type=int, default=0)
    parser.add_argument('--p1-head-size', type=int, default=64)
    parser.add_argument('--fused-head-size', type=int, default=95)
    parser.add_argument('--corpus-source-size', type=int, default=384)
    parser.add_argument('--target-doc-atom-head', type=int, default=12)
    parser.add_argument('--max-pairs-per-query', type=int, default=8)
    parser.add_argument('--pair-doc-atom-head', type=int, default=48)
    parser.add_argument('--protected-doc-atom-head', type=int, default=32)
    parser.add_argument('--protected-tail-k', type=int, default=256)
    parser.add_argument('--limit-queries', type=int, default=0)
    return parser.parse_args()


def load_protected_doc_atoms(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    entries: list[Any],
) -> dict[str, dict[str, dict[int, float]]]:
    ids_by_dataset: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        for doc_id in entry.baseline_docs[:args.protected_tail_k]:
            ids_by_dataset[entry.dataset].add(str(doc_id))

    result = {}
    for dataset, doc_ids in ids_by_dataset.items():
        eval_args = build_eval_args(
            args,
            dataset=dataset,
            preserve_top_k=args.preserve_top_k,
        )
        raw = load_doc_atoms(
            conn,
            relation=eval_args.doc_atom_table,
            doc_ids=doc_ids,
        )
        result[dataset] = {
            doc_id: top_atom_map(row, head=args.protected_doc_atom_head)
            for doc_id, row in raw.items()
        }
    return result


def policy_passes(policy: str, *, head: Any, positive: int, negative: int) -> bool:
    if policy == 'pair_target':
        return positive > negative
    if policy == 'pair_target_head_any':
        return positive > negative and head.head_align > 0.0
    if policy == 'pair_target_head_ge_tail':
        return positive > negative and head.head_align >= head.tail_align
    if policy == 'pair_target_tail_zero':
        return positive > negative and head.tail_align <= 0.0
    if policy == 'pair_target_head2_tail':
        return positive > negative and head.head_align >= 2.0 * head.tail_align
    raise ValueError(f'unknown policy: {policy}')


def add_policy_counts(
    counter: Counter[str],
    *,
    entry: Any,
    policy: str,
    selected: set[int],
) -> None:
    target = set(entry.target_atoms)
    risk = set(entry.negative_only_atoms)
    visible = {int(row['atom_id']) for row in entry.candidate_rows} & target
    prefix = f'{policy}.'
    counter[prefix + 'queries'] += 1
    counter[prefix + 'query_any_selected_target'] += int(bool(selected & target))
    counter[prefix + 'selected'] += len(selected)
    counter[prefix + 'selected_risk'] += len(selected & risk)
    counter[prefix + 'selected_target'] += len(selected & target)
    counter[prefix + 'target'] += len(target)
    counter[prefix + 'visible_target'] += len(visible)


def summarize(counter: Counter[str], policy: str) -> dict[str, Any]:
    prefix = f'{policy}.'
    selected = int(counter[prefix + 'selected'])
    target = int(counter[prefix + 'target'])
    visible = int(counter[prefix + 'visible_target'])
    queries = int(counter[prefix + 'queries'])
    return {
        'queries': queries,
        'query_any_selected_target_share': share(
            counter[prefix + 'query_any_selected_target'],
            queries,
        ),
        'risk_share': share(counter[prefix + 'selected_risk'], selected),
        'selected': selected,
        'selected_per_query': share(selected, queries),
        'target_recall': share(counter[prefix + 'selected_target'], target),
        'target_share': share(counter[prefix + 'selected_target'], selected),
        'visible_target_recall': share(
            counter[prefix + 'selected_target'],
            visible,
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    ensure_eval_compat_args(args)
    entries = collect_entries(args)
    with psycopg.connect(args.dsn) as conn:
        pair_doc_atoms = load_pair_doc_atoms(conn, args=args, entries=entries)
        protected_doc_atoms = load_protected_doc_atoms(
            conn,
            args=args,
            entries=entries,
        )

    counters: dict[str, Counter[str]] = {
        'all': Counter(),
        'eval': Counter(),
        'train': Counter(),
    }
    dataset_counters: dict[str, Counter[str]] = defaultdict(Counter)

    for entry in entries:
        split = 'train' if entry.split == 'train' else 'eval'
        witness_by_atom = witness_support_by_atom(
            doc_atoms_by_dataset=pair_doc_atoms,
            entry=entry,
        )
        head_by_atom = head_support_by_atom(
            doc_atoms_by_dataset=protected_doc_atoms,
            entry=entry,
            preserve_top_k=args.preserve_top_k,
            protected_tail_k=args.protected_tail_k,
        )
        for policy in POLICIES:
            selected = set()
            for row in entry.candidate_rows:
                atom_id = int(row['atom_id'])
                if atom_id not in entry.target_atoms:
                    continue
                witness = witness_by_atom[atom_id]
                head = head_by_atom[atom_id]
                if policy_passes(
                    policy,
                    head=head,
                    positive=len(witness.positive_tokens),
                    negative=len(witness.negative_tokens),
                ):
                    selected.add(atom_id)
            add_policy_counts(counters['all'], entry=entry,
                              policy=policy, selected=selected)
            add_policy_counts(counters[split], entry=entry,
                              policy=policy, selected=selected)
            add_policy_counts(dataset_counters[entry.dataset], entry=entry,
                              policy=policy, selected=selected)

    surfaces = {
        'all': {
            policy: summarize(counters['all'], policy)
            for policy in POLICIES
        },
        'eval': {
            policy: summarize(counters['eval'], policy)
            for policy in POLICIES
        },
        'train': {
            policy: summarize(counters['train'], policy)
            for policy in POLICIES
        },
    }
    for dataset, counter in sorted(dataset_counters.items()):
        surfaces[f'dataset:{dataset}'] = {
            policy: summarize(counter, policy)
            for policy in POLICIES
        }

    payload = {
        'config': {
            'datasets': sorted({entry.dataset for entry in entries}),
            'limit_queries': args.limit_queries,
            'policies': POLICIES,
            'training_rows': str(args.training_rows),
        },
        'created_at_unix': time.time(),
        'elapsed_seconds': time.monotonic() - started,
        'interpretation': interpret(surfaces),
        'schema': 'm1303_protected_pair_teacher_v1',
        'surfaces': surfaces,
    }
    output_json = args.output_json or args.output_root / 'm1303_teacher.json'
    output_md = args.output_md or args.output_root / 'm1303_teacher.md'
    payload['outputs'] = {
        'json': str(output_json),
        'markdown': str(output_md),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def interpret(surfaces: dict[str, dict[str, Any]]) -> str:
    eval_rows = surfaces['eval']
    base = eval_rows['pair_target']
    best_safe = max(
        (
            (name, row)
            for name, row in eval_rows.items()
            if name != 'pair_target'
        ),
        key=lambda item: (
            item[1]['target_recall'],
            -item[1]['risk_share'],
        ),
    )
    recall_ratio = share(best_safe[1]['target_recall'], base['target_recall'])
    if recall_ratio >= 0.8 and best_safe[1]['risk_share'] <= base['risk_share']:
        return (
            f'M1303 keeps enough protected-pair target coverage: '
            f"{best_safe[0]} retains {recall_ratio:.3f} of pair_target "
            'recall with no higher risk. Proceed to a small native replay.'
        )
    return (
        f'M1303 protected-pair filters lose too much target coverage. Best '
        f"{best_safe[0]} retains {recall_ratio:.3f} of pair_target recall. "
        'Do not replay until source construction changes.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1303 Protected-Pair Teacher Audit',
        '',
        'M1303 checks whether protected-head constraints can be moved upstream',
        'into teacher/source construction before another native replay.',
        '',
        '## Eval Policies',
        '',
        '| Policy | TargetRecall | VisibleTargetRecall | TargetShare | '
        'RiskShare | Selected/Query | QueryAnyTarget |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for policy, row in payload['surfaces']['eval'].items():
        lines.append(
            f"| `{policy}` | {row['target_recall']:.6f} | "
            f"{row['visible_target_recall']:.6f} | "
            f"{row['target_share']:.6f} | {row['risk_share']:.6f} | "
            f"{row['selected_per_query']:.6f} | "
            f"{row['query_any_selected_target_share']:.6f} |"
        )
    lines.extend([
        '',
        '## Dataset Policies',
        '',
    ])
    for surface, rows in sorted(payload['surfaces'].items()):
        if not surface.startswith('dataset:'):
            continue
        lines.extend([
            f"### {surface.removeprefix('dataset:')}",
            '',
            '| Policy | TargetRecall | RiskShare | Selected/Query |',
            '| --- | ---: | ---: | ---: |',
        ])
        for policy, row in rows.items():
            lines.append(
                f"| `{policy}` | {row['target_recall']:.6f} | "
                f"{row['risk_share']:.6f} | "
                f"{row['selected_per_query']:.6f} |"
            )
        lines.append('')
    lines.extend([
        '## Interpretation',
        '',
        payload['interpretation'],
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': payload['interpretation'],
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'schema': payload['schema'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
