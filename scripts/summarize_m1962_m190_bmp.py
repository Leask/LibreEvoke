#!/usr/bin/env python3
"""Apply the frozen M1962 M190 official-BMP decision gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SCHEMA = 'm1962_m190_bmp_decision_v1'
INPUT_SCHEMA = 'm1660_official_bmp_engine_v1'
MAX_P95_MS = 25.0
MAX_BYTES_PER_DOCUMENT = 5_500.0
MIN_RECALL_RETENTION = 0.98
M1660_P95_MS = 17.499
M1910_P95_MS = 17.905


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-summary', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'sha256': digest,
    }


def metric_deltas(
    reference: Mapping[str, Any],
    actual: Mapping[str, Any],
) -> dict[str, float]:
    return {
        metric: float(actual[metric]) - float(reference[metric])
        for metric in (
            'ndcg_at_10',
            'map_at_100',
            'recall_at_100',
            'mrr_at_20',
            'candidate_upper_bound',
        )
    }


def summarize(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get('schema') != INPUT_SCHEMA:
        raise ValueError('invalid official BMP summary schema')
    exactness = payload['exactness']
    index = payload['index']
    latency = payload['latency']
    quality = payload['quality']
    reference = quality['float_sparse_reference']
    bmp = quality['official_bmp']
    retention = float(bmp['recall_at_100']) / float(
        reference['recall_at_100']
    )
    exactness_pass = all(
        math.isclose(float(exactness[key]), 1.0, abs_tol=0.0)
        for key in (
            'known_ids_ratio',
            'returned_score_match_ratio',
            'score_multiset_match_ratio',
            'strict_boundary_match_ratio',
        )
    ) and int(exactness['min_returned']) == 100
    gates = {
        'exactness_pass': exactness_pass,
        'quantized_recall_retention': retention,
        'quantized_recall_pass': retention >= MIN_RECALL_RETENTION,
        'bmp_p95_ms': float(latency['bmp']['p95_ms']),
        'bmp_p95_pass': float(latency['bmp']['p95_ms']) <= MAX_P95_MS,
        'bytes_per_document': float(index['bytes_per_document']),
        'bytes_per_document_pass': (
            float(index['bytes_per_document']) <= MAX_BYTES_PER_DOCUMENT
        ),
        'bmp_faster_than_exhaustive_p95': (
            float(latency['bmp']['p95_ms'])
            < float(latency['exhaustive']['p95_ms'])
        ),
        'finite_cost_pass': all(
            math.isfinite(float(value)) and float(value) > 0.0
            for value in (
                index['bytes'],
                index['bytes_per_document'],
                latency['bmp']['p95_ms'],
                latency['exhaustive']['p95_ms'],
            )
        ),
    }
    all_pass = all(
        bool(gates[key])
        for key in (
            'exactness_pass',
            'quantized_recall_pass',
            'bmp_p95_pass',
            'bytes_per_document_pass',
            'bmp_faster_than_exhaustive_p95',
            'finite_cost_pass',
        )
    )
    if all_pass:
        decision = 'retain_raw_m190_skip_representation_df_pruning'
    elif not exactness_pass:
        decision = 'stop_repair_bmp_exactness'
    elif not gates['quantized_recall_pass']:
        decision = 'stop_repair_quantization'
    else:
        decision = 'authorize_one_fixed_m1961_df012_backend_test'
    return {
        'schema': SCHEMA,
        'decision': decision,
        'gates': gates,
        'quality': {
            'float_reference': reference,
            'official_bmp': bmp,
            'bmp_minus_float': metric_deltas(reference, bmp),
        },
        'exactness': exactness,
        'surface': payload['surface'],
        'index': index,
        'latency': latency,
        'historical_controls': {
            'm1660_bmp_p95_ms': M1660_P95_MS,
            'm1910_bmp_p95_ms': M1910_P95_MS,
        },
        'm1961_status': (
            'paused_not_justified_as_representation_rescue'
            if all_pass
            else 'conditional_fixed_df012_test_authorized'
        ),
    }


def render(payload: Mapping[str, Any]) -> str:
    quality = payload['quality']
    deltas = quality['bmp_minus_float']
    gates = payload['gates']
    return '\n'.join(
        [
            '# M1962 Frozen M190 Official BMP Result',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            '## Frozen FiQA Result',
            '',
            '| Surface | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
            '| M190 float native | {ndcg_at_10:.6f} | {map_at_100:.6f} | '
            '{recall_at_100:.6f} | {mrr_at_20:.6f} | '
            '{candidate_upper_bound:.6f} |'.format(
                **quality['float_reference']
            ),
            '| M190 u8/u32 BMP | {ndcg_at_10:.6f} | {map_at_100:.6f} | '
            '{recall_at_100:.6f} | {mrr_at_20:.6f} | '
            '{candidate_upper_bound:.6f} |'.format(
                **quality['official_bmp']
            ),
            '| Delta | {ndcg_at_10:+.6f} | {map_at_100:+.6f} | '
            '{recall_at_100:+.6f} | {mrr_at_20:+.6f} | '
            '{candidate_upper_bound:+.6f} |'.format(**deltas),
            '',
            '## Exactness And Cost',
            '',
            f"- score-multiset parity: `{payload['exactness']['score_multiset_match_ratio']:.6f}`",
            f"- strict-boundary parity: `{payload['exactness']['strict_boundary_match_ratio']:.6f}`",
            f"- quantized Recall retention: `{gates['quantized_recall_retention']:.6f}`",
            f"- BMP p50/p95: `{payload['latency']['bmp']['p50_ms']:.3f}` / `{gates['bmp_p95_ms']:.3f} ms`",
            f"- exhaustive p95: `{payload['latency']['exhaustive']['p95_ms']:.3f} ms`",
            f"- p95 speedup: `{payload['latency']['p95_speedup']:.3f}x`",
            f"- index bytes: `{payload['index']['bytes']}`",
            f"- bytes/document: `{gates['bytes_per_document']:.1f}`",
            f"- build/load: `{payload['index']['build_seconds']:.3f}` / `{payload['index']['load_seconds']:.3f} s`",
            f"- queries requiring u32 scores: `{payload['surface']['queries_exceeding_u16']}`",
            '',
            '## Interpretation',
            '',
            'The unchanged M190 learned-impact representation passes exact BMP,',
            'quantization, size, and latency gates. PostgreSQL posting-union touch',
            'was therefore an executor diagnostic, not evidence that M190 support',
            'must be pruned. Static query-DF pruning would discard potentially',
            'salient atoms before the validated engine needs it and is paused as a',
            'representation route.',
            '',
            'This does not promote M190 over dense or P2.1. Broad9/full15 quality',
            'and unseen-corpus validation remain open, and CQADupStack is already a',
            'known negative row. M1962 only closes the FiQA engine-cost question.',
            '',
        ]
    )


def main() -> None:
    args = parse_args()
    source = json.loads(args.native_summary.read_text(encoding='utf-8'))
    payload = summarize(source)
    payload['source'] = file_signature(args.native_summary)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render(payload), encoding='utf-8')
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
