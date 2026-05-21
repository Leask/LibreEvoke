#!/usr/bin/env python3
"""Report the best possible BM25v deep-fusion source scheduler savings."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_JSON = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-deep-fusion-scheduler-oracle-q20.json',
)
DEFAULT_OUTPUT_MD = Path('BM25v_Deep_Fusion_Scheduler_Oracle_Report.md')
DEFAULT_EPSILONS = '0,0.01,0.02,0.05'


@dataclass(frozen=True)
class ArtifactSpec:
    label: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate perfect source-scheduler upper bounds.',
    )
    parser.add_argument(
        '--artifact',
        action='append',
        default=[],
        metavar='LABEL=PATH',
        help='Entry-selection artifact to analyze.',
    )
    parser.add_argument(
        '--alternate-selector',
        default='fused_lexprobe_vector_knn',
    )
    parser.add_argument('--target-selector', default='fused_probe')
    parser.add_argument('--query-class', default='hybrid')
    parser.add_argument('--epsilons', default=DEFAULT_EPSILONS)
    parser.add_argument('--output-json', type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument('--output-md', type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def parse_artifacts(values: list[str]) -> list[ArtifactSpec]:
    specs: list[ArtifactSpec] = []
    for value in values:
        if '=' not in value:
            raise ValueError(f'artifact must be LABEL=PATH: {value}')
        label, path = value.split('=', 1)
        specs.append(ArtifactSpec(label=label, path=Path(path)))
    if specs:
        return specs
    return [
        ArtifactSpec(
            'k32_b2048',
            Path(
                'docs/performance/data/diagnostics/'
                'bm25v-deep-fusion-entry-selection-5k-q20-'
                'vector-knn-k32-b2048-v336.json',
            ),
        ),
        ArtifactSpec(
            'k64_b2048',
            Path(
                'docs/performance/data/diagnostics/'
                'bm25v-deep-fusion-entry-selection-5k-q20-'
                'vector-knn-k64-b2048-v336.json',
            ),
        ),
        ArtifactSpec(
            'k32_b3072',
            Path(
                'docs/performance/data/diagnostics/'
                'bm25v-deep-fusion-entry-selection-5k-q20-'
                'vector-knn-k32-b3072-v336.json',
            ),
        ),
        ArtifactSpec(
            'k32_b4096',
            Path(
                'docs/performance/data/diagnostics/'
                'bm25v-deep-fusion-entry-selection-5k-q20-'
                'vector-knn-k32-b4096-v336.json',
            ),
        ),
    ]


def vector_work(row: dict[str, Any]) -> float:
    counts = row['source_counts']
    return float(
        counts.get('vector_probe_touched', 0) +
        counts.get('vector_hub_touched', 0) +
        counts.get('vector_knn_docs_scored', 0) +
        counts.get('vector_graph_docs_scored', 0) +
        counts.get('vector_ivf_docs_scored', 0)
    )


def iter_query_pairs(
    data: dict[str, Any],
    query_class: str,
    target_selector: str,
    alternate_selector: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for dataset_result in data['results'].values():
        query_classes = dataset_result['query_classes']
        target_rows = query_classes[query_class][target_selector]['queries']
        alternate_rows = query_classes[query_class][alternate_selector][
            'queries'
        ]
        pairs.extend(zip(target_rows, alternate_rows))
    return pairs


def analyze_artifact(
    spec: ArtifactSpec,
    epsilons: list[float],
    query_class: str,
    target_selector: str,
    alternate_selector: str,
) -> dict[str, Any]:
    data = json.loads(spec.path.read_text(encoding='utf-8'))
    pairs = iter_query_pairs(
        data,
        query_class,
        target_selector,
        alternate_selector,
    )
    target_overlap = sum(
        target['topk_overlap_vs_exact'] for target, _alternate in pairs
    ) / len(pairs)
    alternate_overlap = sum(
        alternate['topk_overlap_vs_exact'] for _target, alternate in pairs
    ) / len(pairs)
    target_work = sum(vector_work(target) for target, _alternate in pairs)
    alternate_work = sum(vector_work(alternate) for _target, alternate in pairs)
    epsilon_rows = []
    for epsilon in epsilons:
        safe = 0
        oracle_overlap = 0.0
        oracle_work = 0.0
        for target, alternate in pairs:
            target_score = target['topk_overlap_vs_exact']
            alternate_score = alternate['topk_overlap_vs_exact']
            if alternate_score + epsilon >= target_score:
                safe += 1
                oracle_overlap += alternate_score
                oracle_work += vector_work(alternate)
            else:
                oracle_overlap += target_score
                oracle_work += vector_work(target)
        epsilon_rows.append({
            'epsilon': epsilon,
            'safe_query_ratio': safe / float(len(pairs)),
            'oracle_overlap_vs_exact': oracle_overlap / float(len(pairs)),
            'oracle_vector_work': oracle_work / float(len(pairs)),
            'vector_work_savings_ratio': 1.0 - oracle_work / target_work,
        })
    return {
        'label': spec.label,
        'path': str(spec.path),
        'query_count': len(pairs),
        'target_selector': target_selector,
        'alternate_selector': alternate_selector,
        'target_overlap_vs_exact': target_overlap,
        'alternate_overlap_vs_exact': alternate_overlap,
        'target_vector_work': target_work / float(len(pairs)),
        'alternate_vector_work': alternate_work / float(len(pairs)),
        'oracle_by_epsilon': epsilon_rows,
    }


def format_percent(value: float) -> str:
    return f'{value * 100.0:.1f}%'


def write_markdown(
    output: Path,
    analyses: list[dict[str, Any]],
    epsilons: list[float],
) -> None:
    lines = [
        '# BM25v Deep Fusion Scheduler Oracle Report',
        '',
        'This report asks a deliberately optimistic question: if a perfect',
        'source scheduler already knew when the cheaper vector entry source was',
        'safe, how much vector scoring work could it save while preserving the',
        '`fused_probe` quality target?',
        '',
        'The alternate source here is `fused_lexprobe_vector_knn`. Final graph',
        'traversal and rerank remain exact over admitted candidates; this report',
        'only evaluates whether a scheduler can avoid the broad vector probe.',
        '',
        '## Inputs',
        '',
        '| Label | Queries | Target overlap | Alternate overlap | Target vector work | Alternate vector work |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for item in analyses:
        lines.append(
            '| {label} | {queries} | {target:.4f} | {alternate:.4f} | '
            '{target_work:.0f} | {alternate_work:.0f} |'.format(
                label=item['label'],
                queries=item['query_count'],
                target=item['target_overlap_vs_exact'],
                alternate=item['alternate_overlap_vs_exact'],
                target_work=item['target_vector_work'],
                alternate_work=item['alternate_vector_work'],
            )
        )
    lines.extend([
        '',
        '## Perfect Scheduler Upper Bound',
        '',
        '`epsilon` means the cheaper KNN path is allowed when its overlap is',
        'within `epsilon` of the `fused_probe` overlap for that query. `0.00` is',
        'the no-quality-loss upper bound.',
        '',
        '| Label | epsilon | Safe queries | Oracle overlap | Oracle vector work | Vector work saved |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for item in analyses:
        for row in item['oracle_by_epsilon']:
            if row['epsilon'] not in epsilons:
                continue
            lines.append(
                '| {label} | {epsilon:.2f} | {safe} | {overlap:.4f} | '
                '{work:.0f} | {saved} |'.format(
                    label=item['label'],
                    epsilon=row['epsilon'],
                    safe=format_percent(row['safe_query_ratio']),
                    overlap=row['oracle_overlap_vs_exact'],
                    work=row['oracle_vector_work'],
                    saved=format_percent(row['vector_work_savings_ratio']),
                )
            )
    lines.extend([
        '',
        '## Decision',
        '',
        'A perfect scheduler over the tested kNN entry sources is not enough to',
        'make deep-fusion graph entry selection a promotion candidate:',
        '',
        '- at zero quality loss, the best saving is only about `6%` vector work;',
        '- allowing roughly `0.01` overlap slack raises the best saving to about',
        '  `13%`, but this already accepts measurable ranking loss;',
        '- the higher-quality `4096` kNN budget is more expensive than the broad',
        '  vector probe once hub seed scoring is counted;',
        '- therefore the remaining blocker is not scheduler policy alone. It is',
        '  the lack of a genuinely cheaper vector evidence source or a physical',
        '  layout that avoids broad vector score materialization.',
        '',
        'This closes the current fixed-budget ANN/source-scheduler exploration.',
        'Source-Union V0 remains the productization baseline. Further deep',
        'fusion work should require a new physical idea, not more threshold',
        'tuning over the same sources.',
        '',
    ])
    output.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    args = parse_args()
    epsilons = [float(item) for item in args.epsilons.split(',') if item]
    analyses = [
        analyze_artifact(
            spec,
            epsilons,
            args.query_class,
            args.target_selector,
            args.alternate_selector,
        )
        for spec in parse_artifacts(args.artifact)
    ]
    output = {
        'query_class': args.query_class,
        'target_selector': args.target_selector,
        'alternate_selector': args.alternate_selector,
        'epsilons': epsilons,
        'analyses': analyses,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, indent=2),
        encoding='utf-8',
    )
    write_markdown(args.output_md, analyses, epsilons)
    print(args.output_json)
    print(args.output_md)


if __name__ == '__main__':
    main()
