#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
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
    parser.add_argument(
        '--clearml-project',
        default=None,
        help='Optional ClearML project name. Tracking is disabled when omitted.',
    )
    parser.add_argument('--clearml-task-name', default=None)
    parser.add_argument(
        '--clearml-api-host',
        default=None,
        help='ClearML API host, for example http://host:8008.',
    )
    parser.add_argument('--clearml-web-host', default=None)
    parser.add_argument('--clearml-files-host', default=None)
    parser.add_argument('--clearml-access-key', default=None)
    parser.add_argument('--clearml-secret-key', default=None)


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
    if args.aim_repo is None and args.clearml_project is None:
        return None
    if args.clearml_project is not None:
        return make_clearml_task(
            args=args,
            run_kind=run_kind,
            hparams=hparams,
        )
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


def make_clearml_task(
    *,
    args: argparse.Namespace,
    run_kind: str,
    hparams: dict[str, Any],
) -> Any:
    try:
        from clearml import Task
    except ImportError as exc:
        raise RuntimeError(
            'ClearML tracking requested, but the `clearml` package is not '
            'installed.'
        ) from exc

    api_host = args.clearml_api_host or os.environ.get('CLEARML_API_HOST')
    web_host = args.clearml_web_host or os.environ.get('CLEARML_WEB_HOST')
    files_host = args.clearml_files_host or os.environ.get('CLEARML_FILES_HOST')
    access_key = (
        args.clearml_access_key
        or os.environ.get('CLEARML_ACCESS_KEY')
        or os.environ.get('CLEARML_API_ACCESS_KEY')
    )
    secret_key = (
        args.clearml_secret_key
        or os.environ.get('CLEARML_SECRET_KEY')
        or os.environ.get('CLEARML_API_SECRET_KEY')
    )

    if api_host or web_host or files_host:
        if api_host:
            os.environ['CLEARML_API_HOST'] = str(api_host)
        if web_host:
            os.environ['CLEARML_WEB_HOST'] = str(web_host)
        if files_host:
            os.environ['CLEARML_FILES_HOST'] = str(files_host)
        if access_key:
            os.environ['CLEARML_API_ACCESS_KEY'] = str(access_key)
        if secret_key:
            os.environ['CLEARML_API_SECRET_KEY'] = str(secret_key)
        Task.set_credentials(
            api_host=api_host,
            web_host=web_host,
            files_host=files_host,
            key=access_key,
            secret=secret_key,
            store_conf_file=False,
        )
    task = Task.init(
        project_name=str(args.clearml_project),
        task_name=str(args.clearml_task_name or args.aim_run_name or run_kind),
        auto_connect_frameworks=False,
    )
    task.connect(
        {
            'hparams': _sanitize(hparams),
            'run_kind': run_kind,
        },
        name='configuration',
    )
    return task


def track_aim_metrics(
    run: Any | None,
    metrics: dict[str, Any],
    *,
    step: int,
    context: dict[str, Any] | None = None,
) -> None:
    if run is None:
        return
    if hasattr(run, 'get_logger'):
        logger = run.get_logger()
        series = ','.join(
            f'{key}={value}'
            for key, value in sorted((context or {}).items())
        )
        series = series or 'default'
        for name, value in metrics.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                logger.report_scalar(
                    title=name,
                    series=series,
                    value=float(value),
                    iteration=step,
                )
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
