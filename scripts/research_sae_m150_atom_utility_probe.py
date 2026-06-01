#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from research_sae_common import write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Analyze atom utility from C8/C9 recovered-positive examples. '
            'This is a lightweight follow-up over diagnostic artifacts.'
        ),
    )
    parser.add_argument('--root-cause-json', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def build_report(payload: dict[str, Any]) -> str:
    lines = [
        '# M150 Atom Utility Probe',
        '',
        'This lightweight probe summarizes atoms appearing in recovered '
        'qrel-positive examples that were below SAE top100.',
        '',
        '## Top Atoms In Recovered Positives',
        '',
        '| Atom | Count | Mean contribution | Mean DF ratio |',
        '| ---: | ---: | ---: | ---: |',
    ]
    for row in payload['top_recovered_positive_atoms']:
        lines.append(
            f"| {row['atom']} | {row['count']} | "
            f"{row['mean_score']:.6f} | {row['mean_df_ratio']:.4f} |",
        )
    lines.extend(['', '## Reading', ''])
    lines.extend(payload['interpretation'])
    lines.append('')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(args.root_cause_json.read_text(encoding='utf-8'))
    atom_rows: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for example in payload.get('examples') or []:
        for atom in example.get('top_shared_atoms') or []:
            atom_rows[int(atom['atom'])].append(
                (float(atom['score']), float(atom['df_ratio'])),
            )

    top_atoms = []
    for atom, rows in atom_rows.items():
        scores = [score for score, _df_ratio in rows]
        df_ratios = [df_ratio for _score, df_ratio in rows]
        top_atoms.append({
            'atom': atom,
            'count': len(rows),
            'mean_df_ratio': sum(df_ratios) / len(df_ratios),
            'mean_score': sum(scores) / len(scores),
        })
    top_atoms.sort(
        key=lambda row: (row['count'], row['mean_score']),
        reverse=True,
    )

    interpretation = [
        '- This artifact only sees positive recovered examples, so it cannot '
        'yet estimate true atom utility. It identifies candidate atoms for the '
        'next win/loss diagnostic.',
        '- The next useful probe must compare these atoms against false '
        'positives above the same rank100 cutoff. Positive-only statistics are '
        'insufficient for a serving scorer.',
    ]
    output = {
        'config': {'root_cause_json': str(args.root_cause_json)},
        'interpretation': interpretation,
        'top_recovered_positive_atoms': top_atoms[:50],
    }
    write_json(args.output_dir / 'm150_atom_utility_probe.json', output)
    (args.output_dir / 'm150_atom_utility_probe.md').write_text(
        build_report(output),
        encoding='utf-8',
    )
    print(json.dumps({
        'output_dir': str(args.output_dir),
        'top_atoms': top_atoms[:10],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
