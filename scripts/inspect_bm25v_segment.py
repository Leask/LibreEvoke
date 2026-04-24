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
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    header = segment_format.read_segment_header(args.segment)
    payload = segment_format.segment_summary(header)
    payload['path'] = str(args.segment)

    if args.output:
        write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
