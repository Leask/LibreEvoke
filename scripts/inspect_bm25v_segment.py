#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bm25v_segment_format as segment_format


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Inspect a BM25v V1 binary generation segment.'
    )
    parser.add_argument(
        'segment',
        type=Path,
        help='Path to a .bm25vseg file.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='Optional JSON output path.',
    )
    parser.add_argument(
        '--layout-only',
        action='store_true',
        help='Only print shard-forest layout metadata diagnostics.',
    )
    parser.add_argument(
        '--no-raw-layout',
        action='store_true',
        help='Hide raw layout_metadata JSON and keep the stable summary.',
    )
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def drop_raw_layout_metadata(payload: dict[str, object]) -> None:
    shard_forest = payload.get('shard_forest_metadata')
    if isinstance(shard_forest, dict):
        shard_forest.pop('layout_metadata', None)


def layout_payload(
    path: Path,
    payload: dict[str, object],
    no_raw_layout: bool,
) -> dict[str, object]:
    shard_forest = payload.get('shard_forest_metadata')
    if not isinstance(shard_forest, dict):
        return {
            'format': 'bm25v_shard_forest_layout_metadata_v1',
            'path': str(path),
            'has_shard_forest_metadata': False,
            'has_layout_metadata': False,
        }

    layout_metadata = shard_forest.get('layout_metadata')
    layout_summary = shard_forest.get('layout_metadata_summary')
    result: dict[str, object] = {
        'format': 'bm25v_shard_forest_layout_metadata_v1',
        'path': str(path),
        'has_shard_forest_metadata': True,
        'has_layout_metadata': isinstance(layout_metadata, dict),
        'layout_metadata_bytes': shard_forest.get(
            'layout_metadata_bytes',
            0,
        ),
    }
    if isinstance(layout_summary, dict):
        result['layout_metadata_summary'] = layout_summary
    if isinstance(layout_metadata, dict) and not no_raw_layout:
        result['layout_metadata'] = layout_metadata
    return result


def main() -> int:
    args = parse_args()
    payload = segment_format.segment_file_summary(args.segment)
    payload['path'] = str(args.segment)
    if args.layout_only:
        payload = layout_payload(
            args.segment,
            payload,
            args.no_raw_layout,
        )
    elif args.no_raw_layout:
        drop_raw_layout_metadata(payload)

    if args.output:
        write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
