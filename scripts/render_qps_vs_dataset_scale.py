#!/usr/bin/env python3
"""Render a QPS-vs-dataset-scale SVG chart from the PG18 matrix JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path('/Users/leask/Documents/II/psql_bm25s')
INPUT_JSON = (
    ROOT
    / 'docs/performance/data/diagnostics/'
    / 'pg18-beir-extension-matrix-current-2026-03-31.json'
)
OUTPUT_SVG = (
    ROOT
    / 'docs/performance/reports/'
    / 'pg18-qps-vs-dataset-scale-2026-03-31.svg'
)

WIDTH = 1600
HEIGHT = 980
LEFT = 120
RIGHT = 60
TOP = 90
BOTTOM = 260
PLOT_W = WIDTH - LEFT - RIGHT
PLOT_H = HEIGHT - TOP - BOTTOM

ENGINES = [
    ('upstream_bm25s', 'upstream bm25s', '#1f77b4', 'circle'),
    ('psql_bm25s_ids', 'psql_bm25s ids', '#d62728', 'triangle_up'),
    ('psql_bm25s_text', 'psql_bm25s text[]', '#ff7f0e', 'triangle_down'),
    ('pg_search', 'pg_search', '#2ca02c', 'square'),
    ('vchord_bm25', 'vchord_bm25', '#9467bd', 'diamond'),
]


def human_count(value: int) -> str:
    if value >= 1_000_000:
        return f'{value / 1_000_000:.1f}M'
    if value >= 1_000:
        return f'{value / 1_000:.0f}K'
    return str(value)


def human_time(seconds: float) -> str:
    if seconds >= 3600:
        return f'{seconds / 3600:.1f}h'
    if seconds >= 60:
        return f'{seconds / 60:.1f}m'
    return f'{seconds:.2f}s'


def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    size: int = 16,
    weight: str = '400',
    fill: str = '#222',
    anchor: str = 'middle',
) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" '
        f'font-family="ui-sans-serif, system-ui, sans-serif">{text}</text>'
    )


def svg_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = '#bbb',
    width: float = 1.0,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ''
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
        f'x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{stroke}" stroke-width="{width:.2f}"{dash_attr}/>'
    )


def marker_svg(x: float, y: float, kind: str, color: str) -> str:
    if kind == 'circle':
        return (
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.5" '
            f'fill="{color}" stroke="white" stroke-width="1.5"/>'
        )
    if kind == 'square':
        size = 10
        return (
            f'<rect x="{x - size / 2:.2f}" y="{y - size / 2:.2f}" '
            f'width="{size}" height="{size}" fill="{color}" '
            f'stroke="white" stroke-width="1.5"/>'
        )
    if kind == 'diamond':
        points = [
            (x, y - 6.5),
            (x + 6.5, y),
            (x, y + 6.5),
            (x - 6.5, y),
        ]
    elif kind == 'triangle_up':
        points = [
            (x, y - 7),
            (x + 7, y + 6),
            (x - 7, y + 6),
        ]
    elif kind == 'triangle_down':
        points = [
            (x, y + 7),
            (x + 7, y - 6),
            (x - 7, y - 6),
        ]
    else:
        raise ValueError(f'unknown marker: {kind}')
    pts = ' '.join(f'{px:.2f},{py:.2f}' for px, py in points)
    return (
        f'<polygon points="{pts}" fill="{color}" '
        f'stroke="white" stroke-width="1.5"/>'
    )


def load_rows() -> list[dict[str, object]]:
    with INPUT_JSON.open() as fh:
        data = json.load(fh)
    rows = []
    for dataset, payload in data['results'].items():
        row = {
            'dataset': dataset,
            'documents': payload['stats']['documents'],
            'queries': payload['stats']['queries'],
            'series': {},
        }
        for key, _, _, _ in ENGINES:
            entry = payload[key]
            row['series'][key] = {
                'qps': float(entry['query']['qps']),
                'build_ms': float(entry['build_ms']),
            }
        rows.append(row)
    rows.sort(key=lambda row: row['documents'])
    return rows


def log_scale(value: float, minimum: float, maximum: float, span: float) -> float:
    return (
        math.log10(value) - math.log10(minimum)
    ) / (
        math.log10(maximum) - math.log10(minimum)
    ) * span


def main() -> None:
    rows = load_rows()
    min_docs = min(row['documents'] for row in rows)
    max_docs = max(row['documents'] for row in rows)
    min_qps = min(
        row['series'][engine]['qps']
        for row in rows
        for engine, _, _, _ in ENGINES
    )
    max_qps = max(
        row['series'][engine]['qps']
        for row in rows
        for engine, _, _, _ in ENGINES
    )

    x_min = 10 ** math.floor(math.log10(min_docs))
    x_max = 10 ** math.ceil(math.log10(max_docs))
    y_min = 10 ** math.floor(math.log10(min_qps))
    y_max = 10 ** math.ceil(math.log10(max_qps))

    parts: list[str] = []
    add = parts.append

    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">'
    )
    add(
        '<rect width="100%" height="100%" fill="#fffdf8"/>'
    )
    add(svg_text(WIDTH / 2, 42, 'QPS vs Dataset Scale (PG18 BEIR Matrix)',
                 size=28, weight='700'))
    add(
        svg_text(
            WIDTH / 2,
            68,
            'x-axis: document count (log scale) | y-axis: query throughput '
            'QPS (log scale)',
            size=15,
            fill='#555',
        )
    )

    # Grid lines.
    for power in range(int(math.log10(x_min)), int(math.log10(x_max)) + 1):
        value = 10 ** power
        x = LEFT + log_scale(value, x_min, x_max, PLOT_W)
        add(svg_line(x, TOP, x, TOP + PLOT_H, stroke='#e8e2d6', width=1))
        add(svg_text(x, TOP + PLOT_H + 24, human_count(value),
                     size=13, fill='#666'))

    for power in range(int(math.log10(y_min)), int(math.log10(y_max)) + 1):
        value = 10 ** power
        y = TOP + PLOT_H - log_scale(value, y_min, y_max, PLOT_H)
        add(svg_line(LEFT, y, LEFT + PLOT_W, y, stroke='#e8e2d6', width=1))
        add(svg_text(LEFT - 16, y + 4, human_count(value),
                     size=13, fill='#666', anchor='end'))

    add(svg_line(LEFT, TOP, LEFT, TOP + PLOT_H, stroke='#444', width=1.5))
    add(
        svg_line(
            LEFT,
            TOP + PLOT_H,
            LEFT + PLOT_W,
            TOP + PLOT_H,
            stroke='#444',
            width=1.5,
        )
    )

    # Series lines and markers.
    for key, label, color, marker in ENGINES:
        points: list[tuple[float, float]] = []
        for row in rows:
            x = LEFT + log_scale(row['documents'], x_min, x_max, PLOT_W)
            y = TOP + PLOT_H - log_scale(
                row['series'][key]['qps'], y_min, y_max, PLOT_H
            )
            points.append((x, y))
        path = ' '.join(
            [
                f'M {points[0][0]:.2f} {points[0][1]:.2f}',
                *[
                    f'L {x:.2f} {y:.2f}'
                    for x, y in points[1:]
                ],
            ]
        )
        add(
            f'<path d="{path}" fill="none" stroke="{color}" '
            f'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for x, y in points:
            add(marker_svg(x, y, marker, color))

    # Dataset labels with staggered rows.
    label_rows = [TOP + PLOT_H + 56, TOP + PLOT_H + 108, TOP + PLOT_H + 160]
    for idx, row in enumerate(rows):
        x = LEFT + log_scale(row['documents'], x_min, x_max, PLOT_W)
        y_base = TOP + PLOT_H
        y_label = label_rows[idx % len(label_rows)]
        add(svg_line(x, y_base + 2, x, y_label - 28, stroke='#c8c1b4', width=1))
        add(svg_text(x, y_label, row['dataset'], size=13, weight='600'))
        add(
            svg_text(
                x,
                y_label + 18,
                f'{human_count(row["documents"])} docs',
                size=12,
                fill='#666',
            )
        )

    add(svg_text(LEFT + PLOT_W / 2, HEIGHT - 18, 'Dataset size (documents)',
                 size=16, weight='600'))
    add(
        f'<g transform="translate(28 {TOP + PLOT_H / 2}) rotate(-90)">'
        f'{svg_text(0, 0, "Query throughput (QPS)", size=16, weight="600")}'
        f'</g>'
    )

    # Legend.
    legend_x = LEFT + PLOT_W - 230
    legend_y = TOP + 24
    add(
        f'<rect x="{legend_x - 16}" y="{legend_y - 28}" width="242" '
        f'height="168" rx="10" fill="#fffaf0" stroke="#d8cfbf"/>'
    )
    add(svg_text(legend_x + 95, legend_y - 8, 'Engines', size=16,
                 weight='700'))
    for idx, (_, label, color, marker) in enumerate(ENGINES):
        y = legend_y + idx * 28
        add(svg_line(legend_x, y, legend_x + 26, y, stroke=color, width=3))
        add(marker_svg(legend_x + 13, y, marker, color))
        add(svg_text(legend_x + 38, y + 5, label, size=14,
                     fill='#333', anchor='start'))

    add(
        svg_text(
            LEFT,
            HEIGHT - 72,
            'Note: QPS also depends on query count, query length, and token '
            'distribution; scale is the dominant visual guide here.',
            size=13,
            fill='#666',
            anchor='start',
        )
    )
    add(
        svg_text(
            LEFT,
            HEIGHT - 48,
            'Representative largest dataset: msmarco | upstream 1.61 | '
            'ids 59.73 | text[] 46.53 | pg_search 4.44 | vchord 18.20',
            size=13,
            fill='#666',
            anchor='start',
        )
    )
    add('</svg>')

    OUTPUT_SVG.write_text('\n'.join(parts), encoding='utf-8')


if __name__ == '__main__':
    main()
