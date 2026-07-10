#!/usr/bin/env python3
"""M1168 clean-entry tail-delta atom coverage audit.

M1167 says the next useful teacher should start from M1166 clean-entry direct
actions.  M1168 checks whether those direct actions have a compact query-atom
delta between M1129 and M1137, and whether the old M1155/M1151 proposal pool
already covers that delta.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_ATOM_ROOT = Path('runs/m1142_sae_atom_export_shared15_v1')
DEFAULT_M1151_ROOT = Path('runs/m1151_admission_proxy_recovery_v1')
DEFAULT_M1155_ROOT = Path('runs/m1155_marginal_atom_admission_v1')
DEFAULT_M1166_ROOT = Path('runs/m1166_direct_action_witness_teacher_v1')
DEFAULT_OUTPUT_ROOT = Path(
    'runs/m1168_clean_entry_tail_delta_atom_coverage_v1',
)
TOP_KS = (1, 2, 4, 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Audit M1137-M1129 query atom delta coverage.',
    )
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--m1151-root', type=Path, default=DEFAULT_M1151_ROOT)
    parser.add_argument('--m1155-root', type=Path, default=DEFAULT_M1155_ROOT)
    parser.add_argument('--m1166-root', type=Path, default=DEFAULT_M1166_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_query_atom_maps(path: Path) -> dict[str, dict[int, float]]:
    out = {}
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            query_id = str(row.get('id') or row.get('query_id'))
            impacts = row.get('atom_impacts') or row.get('atom_weights')
            out[query_id] = {
                int(atom_id): float(impact)
                for atom_id, impact in zip(row['atom_ids'], impacts)
            }
    return out


def query_atoms_by_dataset(
    atom_root: Path,
    run_name: str,
    dataset: str,
) -> dict[str, dict[int, float]]:
    path = atom_root / run_name / dataset / 'queries.p1_atoms.jsonl'
    return read_query_atom_maps(path)


def load_m1151_predictions(root: Path) -> dict[tuple[str, str], list[int]]:
    payload = load_json(root / 'admission_proxy.json')
    grouped: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for row in payload['predictions']:
        key = (str(row['dataset']), str(row['query_id']))
        grouped[key].append((int(row['atom_id']), float(row['score'])))
    out = {}
    for key, rows in grouped.items():
        rows.sort(key=lambda item: item[1], reverse=True)
        out[key] = [atom_id for atom_id, _score in rows]
    return out


def load_m1155_proposals(root: Path) -> dict[tuple[str, str], list[int]]:
    payload = load_json(root / 'marginal_atom_replay.json')
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for row in payload['atom_rows']:
        key = (str(row['dataset']), str(row['query_id']))
        grouped[key].append((int(row['atom_rank']), int(row['atom_id'])))
    out = {}
    for key, rows in grouped.items():
        rows.sort(key=lambda item: item[0])
        seen = []
        for _rank, atom_id in rows:
            if atom_id not in seen:
                seen.append(atom_id)
        out[key] = seen
    return out


def positive_delta_atoms(
    base_atoms: dict[int, float],
    tail_atoms: dict[int, float],
) -> list[tuple[int, float]]:
    out = []
    for atom_id in sorted(set(base_atoms) | set(tail_atoms)):
        delta = tail_atoms.get(atom_id, 0.0) - base_atoms.get(atom_id, 0.0)
        if delta > 1.0e-12:
            out.append((atom_id, delta))
    return sorted(out, key=lambda item: (item[1], item[0]), reverse=True)


def coverage_count(target: list[int], proposal: list[int], k: int) -> int:
    return len(set(target[:k]) & set(proposal))


def coverage_flags(
    target_atoms: list[int],
    proposal_atoms: list[int],
    prefix: str,
) -> dict[str, float]:
    out = {}
    proposal_set = set(proposal_atoms)
    for k in TOP_KS:
        top = target_atoms[:k]
        hits = len(set(top) & proposal_set)
        out[f'{prefix}_top{k}_hits'] = float(hits)
        out[f'{prefix}_top{k}_coverage'] = hits / k if k else 0.0
    return out


def row_for(
    witness: dict[str, Any],
    *,
    base_atoms: dict[int, float],
    m1151_atoms: list[int],
    m1155_atoms: list[int],
    tail_atoms: dict[int, float],
) -> dict[str, Any]:
    delta_atoms = positive_delta_atoms(base_atoms, tail_atoms)
    delta_atom_ids = [atom_id for atom_id, _delta in delta_atoms]
    added_atoms = [
        atom_id for atom_id, _delta in delta_atoms
        if atom_id not in base_atoms
    ]
    row = {
        'action': str(witness['action']),
        'base_atom_count': len(base_atoms),
        'class': str(witness['class']),
        'dataset': str(witness['dataset']),
        'delta_positive_atom_count': len(delta_atoms),
        'm1151_top8': m1151_atoms[:8],
        'm1155_proposal_atoms': m1155_atoms[:8],
        'positive_added_atom_count': len(added_atoms),
        'query_id': str(witness['query_id']),
        'tail_atom_count': len(tail_atoms),
        'tail_delta_top8': delta_atom_ids[:8],
        'tail_new_top8': added_atoms[:8],
        'top_delta_sum': sum(delta for _atom_id, delta in delta_atoms[:8]),
    }
    row.update(coverage_flags(delta_atom_ids, m1151_atoms[:8], 'm1151_delta'))
    row.update(coverage_flags(delta_atom_ids, m1155_atoms[:8], 'm1155_delta'))
    row.update(coverage_flags(added_atoms, m1151_atoms[:8], 'm1151_added'))
    row.update(coverage_flags(added_atoms, m1155_atoms[:8], 'm1155_added'))
    return row


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row['class'])].append(row)
    by_class = {}
    numeric_keys = [
        'base_atom_count',
        'delta_positive_atom_count',
        'm1151_delta_top1_coverage',
        'm1151_delta_top4_coverage',
        'm1151_delta_top8_coverage',
        'm1151_added_top4_coverage',
        'm1155_delta_top1_coverage',
        'm1155_delta_top4_coverage',
        'm1155_delta_top8_coverage',
        'm1155_added_top4_coverage',
        'positive_added_atom_count',
        'tail_atom_count',
        'top_delta_sum',
    ]
    for label, label_rows in sorted(grouped.items()):
        by_class[label] = {
            'action_counts': dict(Counter(row['action'] for row in label_rows)),
            'count': len(label_rows),
            'means': {
                key: mean([float(row[key]) for row in label_rows])
                for key in numeric_keys
            },
        }
    return {
        'by_class': by_class,
        'class_counts': dict(Counter(row['class'] for row in rows)),
        'count': len(rows),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    witness = load_json(
        args.m1166_root / 'direct_action_witness_teacher.json',
    )
    m1151 = load_m1151_predictions(args.m1151_root)
    m1155 = load_m1155_proposals(args.m1155_root)
    datasets = sorted({str(row['dataset']) for row in witness['rows']})
    base_by_dataset = {
        dataset: query_atoms_by_dataset(args.atom_root, 'm1129', dataset)
        for dataset in datasets
    }
    tail_by_dataset = {
        dataset: query_atoms_by_dataset(args.atom_root, 'm1137', dataset)
        for dataset in datasets
    }
    rows = []
    for witness_row in witness['rows']:
        key = (str(witness_row['dataset']), str(witness_row['query_id']))
        dataset, query_id = key
        base_atoms = base_by_dataset[dataset].get(query_id, {})
        tail_atoms = tail_by_dataset[dataset].get(query_id, {})
        rows.append(row_for(
            witness_row,
            base_atoms=base_atoms,
            m1151_atoms=m1151.get(key, []),
            m1155_atoms=m1155.get(key, []),
            tail_atoms=tail_atoms,
        ))
    return {
        'query_count': len(rows),
        'rows': rows,
        'schema': 'm1168_clean_entry_tail_delta_atom_coverage_v1',
        'summary': summarize(rows),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1168 Clean-Entry Tail-Delta Atom Coverage',
        '',
        'M1168 compares M1137 tail query atoms against M1129 base query atoms',
        'for M1166 direct-action witness rows.  It checks whether old M1151/',
        'M1155 proposals cover the atom deltas that likely drive protected-tail',
        'direct gains.',
        '',
        f'- query_count: `{payload["query_count"]}`',
        f'- class_counts: `{payload["summary"]["class_counts"]}`',
        '',
        '## Class Summary',
        '',
        '| Class | Count | Actions | Delta atoms | Added atoms | Top delta sum | '
        'M1151 delta@4 | M1151 added@4 | M1155 delta@4 | M1155 added@4 |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for label, row in payload['summary']['by_class'].items():
        means = row['means']
        lines.append(
            f'| `{label}` | {row["count"]} | `{row["action_counts"]}` | '
            f'{means["delta_positive_atom_count"]:.3f} | '
            f'{means["positive_added_atom_count"]:.3f} | '
            f'{means["top_delta_sum"]:.6f} | '
            f'{means["m1151_delta_top4_coverage"]:.3f} | '
            f'{means["m1151_added_top4_coverage"]:.3f} | '
            f'{means["m1155_delta_top4_coverage"]:.3f} | '
            f'{means["m1155_added_top4_coverage"]:.3f} |'
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        '- If clean-entry rows have compact tail deltas but low M1155 coverage,',
        '  the old admission proposal source is misaligned with direct action.',
        '- If M1151 covers the delta but M1155 does not, the truncation/replay',
        '  stage is the bottleneck.',
        '- If neither covers the delta, the new teacher must use tail-delta atoms',
        '  directly instead of recycling M1151/M1155 proposals.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    payload = run(args)
    (args.output_root / 'clean_entry_tail_delta_atom_coverage.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    write_markdown(args.output_root / 'summary.md', payload)
    printable = {
        'class_counts': payload['summary']['class_counts'],
        'query_count': payload['query_count'],
        'summary': payload['summary']['by_class'],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
