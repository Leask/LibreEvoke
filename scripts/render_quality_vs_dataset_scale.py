#!/usr/bin/env python3
"""Render BEIR quality metrics from the local PG18 quality matrix."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = (
    ROOT
    / 'docs/performance/data/diagnostics/'
    / 'pg18-beir-quality-matrix-current-2026-05-06.json'
)
OUTPUT_SVG = (
    ROOT
    / 'docs/performance/reports/'
    / 'pg18-quality-vs-dataset-scale-2026-05-06.svg'
)

WIDTH = 1600
HEIGHT = 1480
LEFT = 96
RIGHT = 48
TOP = 210
BOTTOM = 150
GAP_X = 84
GAP_Y = 120

PANEL_W = (WIDTH - LEFT - RIGHT - GAP_X) / 2
PANEL_H = (HEIGHT - TOP - BOTTOM - GAP_Y) / 2

METRICS = [
    ('ndcg@10', 'NDCG@10'),
    ('map@100', 'MAP@100'),
    ('recall@100', 'Recall@100'),
    ('precision@10', 'Precision@10'),
]

ENGINES = [
    ('upstream_bm25s', 'bm25s', '#1f77b4', 'circle'),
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
) -> str:
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" '
        f'x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{stroke}" stroke-width="{width:.2f}"/>'
    )


def svg_polyline(
    points: list[tuple[float, float]],
    *,
    stroke: str,
    width: float = 2.0,
) -> str:
    pts = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
    return (
        f'<polyline points="{pts}" fill="none" stroke="{stroke}" '
        f'stroke-width="{width:.2f}" stroke-linecap="round" '
        f'stroke-linejoin="round"/>'
    )


def marker_svg(x: float, y: float, kind: str, color: str) -> str:
    if kind == 'circle':
        return (
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.8" '
            f'fill="{color}" stroke="white" stroke-width="1.4"/>'
        )
    if kind == 'square':
        size = 8.8
        return (
            f'<rect x="{x - size / 2:.2f}" y="{y - size / 2:.2f}" '
            f'width="{size}" height="{size}" fill="{color}" '
            f'stroke="white" stroke-width="1.4"/>'
        )
    if kind == 'diamond':
        points = [
            (x, y - 5.8),
            (x + 5.8, y),
            (x, y + 5.8),
            (x - 5.8, y),
        ]
    elif kind == 'triangle_up':
        points = [
            (x, y - 6.2),
            (x + 6.2, y + 5.4),
            (x - 6.2, y + 5.4),
        ]
    elif kind == 'triangle_down':
        points = [
            (x, y + 6.2),
            (x + 6.2, y - 5.4),
            (x - 6.2, y - 5.4),
        ]
    else:
        raise ValueError(f'unknown marker: {kind}')
    pts = ' '.join(f'{px:.2f},{py:.2f}' for px, py in points)
    return (
        f'<polygon points="{pts}" fill="{color}" '
        f'stroke="white" stroke-width="1.4"/>'
    )


def log_x(
    docs: float,
    min_docs: float,
    max_docs: float,
    width: float,
) -> float:
    return (
        math.log10(docs) - math.log10(min_docs)
    ) / (
        math.log10(max_docs) - math.log10(min_docs)
    ) * width


def y_pos(
    value: float,
    panel_y: float,
    panel_h: float,
) -> float:
    clamped = max(0.0, min(1.0, value))
    return panel_y + panel_h - clamped * panel_h


def load_rows() -> list[dict[str, object]]:
    with INPUT_JSON.open(encoding='utf-8') as fh:
        data = json.load(fh)

    rows = []
    for dataset, payload in data['results'].items():
        if 'error' in payload:
            continue
        row: dict[str, object] = {
            'dataset': dataset,
            'documents': payload['stats']['documents'],
            'series': {},
        }
        series: dict[str, dict[str, float]] = {}
        for key, _, _, _ in ENGINES:
            engine_payload = payload.get(key)
            if not isinstance(engine_payload, dict):
                continue
            metrics = engine_payload.get('metrics')
            if not isinstance(metrics, dict):
                continue
            series[key] = {
                metric_key: float(metrics[metric_key])
                for metric_key, _ in METRICS
                if metric_key in metrics
            }
        row['series'] = series
        rows.append(row)
    rows.sort(key=lambda row: row['documents'])
    return rows


def draw_panel(
    parts: list[str],
    rows: list[dict[str, object]],
    metric_key: str,
    metric_label: str,
    panel_x: float,
    panel_y: float,
    min_docs: int,
    max_docs: int,
) -> None:
    add = parts.append
    add(
        f'<rect x="{panel_x:.2f}" y="{panel_y:.2f}" '
        f'width="{PANEL_W:.2f}" height="{PANEL_H:.2f}" '
        'fill="#fffaf0" stroke="#e6dcc8" stroke-width="1.2" rx="12"/>'
    )
    add(svg_text(panel_x + PANEL_W / 2, panel_y - 24, metric_label,
                 size=20, weight='700'))

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = y_pos(tick, panel_y, PANEL_H)
        add(svg_line(panel_x, y, panel_x + PANEL_W, y, stroke='#eadfce'))
        add(svg_text(panel_x - 12, y + 5, f'{tick:.2f}', size=12,
                     fill='#666', anchor='end'))

    x_max = 10 ** math.ceil(math.log10(max_docs))
    start_power = math.ceil(math.log10(min_docs))
    end_power = int(math.log10(x_max))
    for power in range(int(start_power), end_power + 1):
        value = 10 ** power
        x = panel_x + log_x(value, min_docs, x_max, PANEL_W)
        add(svg_line(x, panel_y, x, panel_y + PANEL_H, stroke='#eadfce'))
        add(svg_text(x, panel_y + PANEL_H + 22, human_count(value),
                     size=12, fill='#666'))

    first_x = panel_x + log_x(min_docs, min_docs, x_max, PANEL_W)
    add(svg_line(first_x, panel_y, first_x, panel_y + PANEL_H,
                 stroke='#eadfce'))
    add(svg_text(first_x, panel_y + PANEL_H + 22, human_count(min_docs),
                 size=12, fill='#666'))

    add(svg_line(panel_x, panel_y, panel_x, panel_y + PANEL_H,
                 stroke='#444', width=1.3))
    add(svg_line(panel_x, panel_y + PANEL_H, panel_x + PANEL_W,
                 panel_y + PANEL_H, stroke='#444', width=1.3))

    for key, _, color, marker in ENGINES:
        points: list[tuple[float, float]] = []
        for row in rows:
            series = row['series']
            if key not in series or metric_key not in series[key]:
                continue
            x = panel_x + log_x(row['documents'], min_docs, x_max, PANEL_W)
            y = y_pos(series[key][metric_key], panel_y, PANEL_H)
            points.append((x, y))
        if not points:
            continue
        add(svg_polyline(points, stroke=color, width=2.4))
        for x, y in points:
            add(marker_svg(x, y, marker, color))


def main() -> None:
    rows = load_rows()
    if not rows:
        raise SystemExit('No successful quality rows found')
    min_docs = min(row['documents'] for row in rows)
    max_docs = max(row['documents'] for row in rows)

    parts: list[str] = []
    add = parts.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">'
    )
    add('<rect width="100%" height="100%" fill="#fffdf8"/>')
    add(svg_text(WIDTH / 2, 46, 'Quality vs Dataset Scale',
                 size=30, weight='700'))
    add(
        svg_text(
            WIDTH / 2,
            74,
            'BEIR qrels-only evaluation | top100 retrieval | '
            'x-axis: document count (log scale)',
            size=15,
            fill='#555',
        )
    )

    legend_x = WIDTH / 2 - 390
    legend_y = 110
    add(
        f'<rect x="{legend_x - 22:.2f}" y="{legend_y - 34:.2f}" '
        'width="780" height="74" rx="12" fill="#fffaf0" '
        'stroke="#d8ccb8" stroke-width="1.2"/>'
    )
    for idx, (key, label, color, marker) in enumerate(ENGINES):
        if not any(key in row['series'] for row in rows):
            continue
        x = legend_x + idx * 155
        add(marker_svg(x, legend_y, marker, color))
        add(svg_text(x + 18, legend_y + 5, label, size=14,
                     fill='#333', anchor='start'))

    panel_positions = [
        (LEFT, TOP),
        (LEFT + PANEL_W + GAP_X, TOP),
        (LEFT, TOP + PANEL_H + GAP_Y),
        (LEFT + PANEL_W + GAP_X, TOP + PANEL_H + GAP_Y),
    ]
    for (metric_key, metric_label), (panel_x, panel_y) in zip(
        METRICS,
        panel_positions,
        strict=True,
    ):
        draw_panel(
            parts,
            rows,
            metric_key,
            metric_label,
            panel_x,
            panel_y,
            min_docs,
            max_docs,
        )

    add(
        svg_text(
            WIDTH / 2,
            HEIGHT - 42,
            'Higher is better. Missing engine lines mean the engine was not '
            'available in the local quality run.',
            size=14,
            fill='#666',
        )
    )
    add('</svg>')

    OUTPUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_SVG.write_text('\n'.join(parts) + '\n', encoding='utf-8')
    print(OUTPUT_SVG)


if __name__ == '__main__':
    main()
