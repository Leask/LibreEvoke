#!/usr/bin/env python3
"""M1260 anatomy of high-value large movement exceptions.

M1259 showed that the hard movement veto improves macro score but blocks a few
high-value reserve1 movements.  M1260 audits the rejected large-movement region
only.  The question is whether qrels-free movement features expose a clean
exception source, or whether the signal must move into objective design.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1210_ordered_risk_scale_policy import METRIC_KEYS
from audit_m1210_ordered_risk_scale_policy import fmt_delta
from audit_m1210_ordered_risk_scale_policy import score_delta
from audit_m1259_movement_constraint_stability import RESERVE0
from audit_m1259_movement_constraint_stability import RESERVE1
from audit_m1259_movement_constraint_stability import build_records
from audit_m1259_movement_constraint_stability import parse_args as base_parse_args
from audit_m676_generated_posting_delta_feasibility import metric_delta


DEFAULT_OUTPUT_ROOT = Path('runs/m1260_large_movement_exception_anatomy_v1')


def parse_args() -> argparse.Namespace:
    args = base_parse_args()
    if args.output_root == Path('runs/m1259_movement_constraint_stability_v1'):
        args.output_root = DEFAULT_OUTPUT_ROOT
    return args


def reserve1_delta(record: dict[str, Any]) -> dict[str, float]:
    return metric_delta(
        record['variants'][RESERVE0]['metrics'],
        record['variants'][RESERVE1]['metrics'],
    )


def reason(record: dict[str, Any]) -> str:
    top10 = float(record['features']['top10_new']) > 0.0
    large100 = float(record['features']['top100_new']) >= 3.0
    if top10 and large100:
        return 'top10_and_large100'
    if top10:
        return 'top10_new'
    if large100:
        return 'large100'
    return 'accepted'


def count_bucket(value: float) -> str:
    if value <= 0.0:
        return '0'
    if value <= 1.0:
        return '1'
    if value <= 2.0:
        return '2'
    if value <= 4.0:
        return '3-4'
    return '5+'


def source_bucket(value: float) -> str:
    if value <= 0.0:
        return '0'
    if value < 1.5:
        return 'low'
    if value < 2.5:
        return 'mid'
    return 'high'


def jaccard_bucket(value: float) -> str:
    if value >= 0.99:
        return 'stable'
    if value >= 0.95:
        return 'small'
    if value >= 0.90:
        return 'medium'
    return 'large'


def rank_shift_bucket(value: float) -> str:
    if value < -1.0:
        return 'down_large'
    if value < -0.1:
        return 'down'
    if value > 1.0:
        return 'up_large'
    if value > 0.1:
        return 'up'
    return 'flat'


def buckets_for_record(record: dict[str, Any]) -> list[str]:
    features = record['features']
    return [
        f'reason:{reason(record)}',
        f'top10_new:{count_bucket(float(features["top10_new"]))}',
        f'top20_new:{count_bucket(float(features["top20_new"]))}',
        f'top100_new:{count_bucket(float(features["top100_new"]))}',
        'top10_new_source_count:'
        f'{source_bucket(float(features["top10_new_source_count"]))}',
        'top100_new_source_count:'
        f'{source_bucket(float(features["top100_new_source_count"]))}',
        f'top20_jaccard:{jaccard_bucket(float(features["top20_jaccard"]))}',
        f'top100_jaccard:{jaccard_bucket(float(features["top100_jaccard"]))}',
        f'top20_rank_shift:{rank_shift_bucket(float(features["top20_rank_shift"]))}',
        f'top100_rank_shift:{rank_shift_bucket(float(features["top100_rank_shift"]))}',
    ]


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(records)
    if count == 0:
        return {
            'count': 0,
            'harm_count': 0,
            'help_count': 0,
            'mean_delta': {key: 0.0 for key in METRIC_KEYS},
            'mean_score_delta': 0.0,
        }
    deltas = [reserve1_delta(record) for record in records]
    scores = [score_delta(delta) for delta in deltas]
    return {
        'count': count,
        'harm_count': sum(1 for value in scores if value < 0.0),
        'harm_rate': sum(1 for value in scores if value < 0.0) / count,
        'help_count': sum(1 for value in scores if value > 0.0),
        'help_rate': sum(1 for value in scores if value > 0.0) / count,
        'mean_delta': {
            key: sum(float(delta[key]) for delta in deltas) / count
            for key in METRIC_KEYS
        },
        'mean_score_delta': sum(scores) / count,
        'tie_count': sum(1 for value in scores if value == 0.0),
    }


def bucket_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        for bucket in buckets_for_record(record):
            grouped[bucket].append(record)
    return {
        name: summarize_records(items)
        for name, items in sorted(grouped.items())
    }


def examples(
    records: list[dict[str, Any]],
    *,
    reverse: bool,
    limit: int = 20,
) -> list[dict[str, Any]]:
    scored = []
    for record in records:
        delta = reserve1_delta(record)
        scored.append((score_delta(delta), record, delta))
    output = []
    for score, record, delta in sorted(
        scored,
        key=lambda item: item[0],
        reverse=reverse,
    )[:limit]:
        output.append({
            'dataset': record['dataset'],
            'delta': delta,
            'features': record['features'],
            'query_id': record['query_id'],
            'reason': reason(record),
            'score_delta': score,
        })
    return output


def best_exception_buckets(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows = []
    for name, row in payload['buckets'].items():
        if row['count'] < 10:
            continue
        if row['mean_score_delta'] <= 0.0:
            continue
        rows.append((name, row))
    return sorted(rows, key=lambda item: item[1]['mean_score_delta'], reverse=True)


def interpret(payload: dict[str, Any]) -> str:
    rejected = payload['rejected_summary']
    buckets = best_exception_buckets(payload)
    if not buckets:
        return (
            'No rejected large-movement bucket has enough support and positive '
            'mean score.  Do not add another exception rule from the current '
            'movement feature family; move the signal into objective/source '
            'construction.'
        )
    top_name, top_row = buckets[0]
    if top_row['harm_rate'] > 0.2:
        return (
            f'The best positive bucket `{top_name}` is still high-risk '
            f'(harm_rate={top_row["harm_rate"]:.4f}).  This is useful anatomy, '
            'not a deployable exception rule.'
        )
    if rejected['mean_score_delta'] < 0.0:
        return (
            f'`{top_name}` is a plausible exception source, but the rejected '
            'region overall is negative.  Test it only as a bounded smoke '
            'source, not as broad threshold tuning.'
        )
    return (
        f'`{top_name}` is a supported positive exception bucket.  It is eligible '
        'for a bounded native replay if it also reduces row-level harm.'
    )


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        '# M1260 Large-Movement Exception Anatomy',
        '',
        'M1260 audits only the reserve1 movements rejected by the M1258/M1259',
        'hard movement constraint.',
        '',
        f'- Datasets: `{", ".join(payload["datasets"])}`',
        f'- Rejected queries: `{payload["rejected_summary"]["count"]}`',
        '',
        '## Rejected Region',
        '',
        '| Count | Help | Harm | HelpRate | HarmRate | dRecall | dMAP | dNDCG | dMRR | dCUB | MeanScore |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    row = payload['rejected_summary']
    lines.append(
        f'| {row["count"]} | {row["help_count"]} | {row["harm_count"]} | '
        f'{row["help_rate"]:.4f} | {row["harm_rate"]:.4f} | '
        f'{fmt_delta(row["mean_delta"])} | {row["mean_score_delta"]:.6f} |'
    )
    lines.extend([
        '',
        '## Positive Buckets',
        '',
        '| Bucket | Count | HelpRate | HarmRate | MeanScore | dRecall | dMAP | dNDCG | dMRR | dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    positive = best_exception_buckets(payload)
    for name, bucket in positive[:20]:
        lines.append(
            f'| `{name}` | {bucket["count"]} | '
            f'{bucket["help_rate"]:.4f} | {bucket["harm_rate"]:.4f} | '
            f'{bucket["mean_score_delta"]:.6f} | '
            f'{fmt_delta(bucket["mean_delta"])} |'
        )
    if not positive:
        lines.append('| none | 0 | 0.0000 | 0.0000 | 0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 |')
    lines.extend(['', '## Interpretation', '', interpret(payload), ''])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    built = build_records(args)
    records = built['records']
    rejected = [record for record in records if not record['accepted']]
    output_json = args.output_json or (
        args.output_root / 'm1260_large_movement_exception_anatomy.json'
    )
    output_md = args.output_md or (
        args.output_root / 'm1260_large_movement_exception_anatomy.md'
    )
    payload = {
        'buckets': bucket_summary(rejected),
        'created_at_unix': time.time(),
        'datasets': built['datasets'],
        'elapsed_seconds': time.monotonic() - started,
        'outputs': {
            'json': str(output_json),
            'markdown': str(output_md),
        },
        'rejected_summary': summarize_records(rejected),
        'schema': 'm1260_large_movement_exception_anatomy_v1',
        'top_harm': examples(rejected, reverse=False),
        'top_help': examples(rejected, reverse=True),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'elapsed_seconds': payload['elapsed_seconds'],
        'interpretation': interpret(payload),
        'json': payload['outputs']['json'],
        'markdown': payload['outputs']['markdown'],
        'rejected_summary': payload['rejected_summary'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
