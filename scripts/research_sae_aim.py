#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def add_aim_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        '--aim-repo',
        type=Path,
        default=None,
        help='Optional Aim repo path. Tracking is disabled when omitted.',
    )
    parser.add_argument('--aim-experiment', default='sae-m52')
    parser.add_argument('--aim-run-name', default=None)
    parser.add_argument('--aim-tags', nargs='*', default=[])
    parser.add_argument(
        '--aim-log-system-params',
        action='store_true',
        help='Ask Aim to log package, git, and environment metadata.',
    )
    parser.add_argument(
        '--aim-no-terminal-logs',
        action='store_true',
        help='Disable Aim terminal log capture for this run.',
    )


def _sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def make_aim_run(
    *,
    args: argparse.Namespace,
    run_kind: str,
    hparams: dict[str, Any],
) -> Any | None:
    if args.aim_repo is None:
        return None
    try:
        from aim import Run
    except ImportError as exc:
        raise RuntimeError(
            'Aim tracking requested, but the `aim` package is not installed.'
        ) from exc

    run = Run(
        repo=str(args.aim_repo),
        experiment=args.aim_experiment,
        log_system_params=bool(args.aim_log_system_params),
        capture_terminal_logs=not bool(args.aim_no_terminal_logs),
    )
    run['run_kind'] = run_kind
    if args.aim_run_name:
        run['name'] = args.aim_run_name
    if args.aim_tags:
        for tag in args.aim_tags:
            run.add_tag(str(tag))
    run['hparams'] = _sanitize(hparams)
    return run


def track_aim_metrics(
    run: Any | None,
    metrics: dict[str, Any],
    *,
    step: int,
    context: dict[str, Any] | None = None,
) -> None:
    if run is None:
        return
    for name, value in metrics.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            run.track(float(value), name=name, step=step, context=context or {})


def close_aim_run(run: Any | None) -> None:
    if run is None:
        return
    close = getattr(run, 'close', None)
    if callable(close):
        close()
