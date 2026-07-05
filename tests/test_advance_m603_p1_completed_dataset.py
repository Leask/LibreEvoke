import argparse
import sys

import scripts.advance_m603_p1_completed_dataset as advance_module
from scripts.advance_m603_p1_completed_dataset import build_commands, run


def args(**overrides):
    defaults = {
        'alphas': '0,0.10,0.125',
        'atom_root': 'runs/atoms',
        'baseline_root': 'runs/baselines',
        'clean_heldout_datasets': '',
        'compile_datasets': 'nfcorpus,cqadupstack',
        'dataset': 'cqadupstack',
        'default_split': 'seen_regression',
        'dense_ranking_root': 'runs/dense_rankings',
        'eval_root': 'runs/eval',
        'execute': False,
        'k': 1000,
        'mirror_root': '',
        'output_json': None,
        'query_mode': 'hybrid',
        'row_counts_json': 'runs/row_counts.json',
        'seen_datasets': '',
        'surface': 'official_beir8_partial',
        'sync_source_root': 'spark-2:/remote/atoms',
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_build_commands_orders_sync_gate_eval_compile() -> None:
    commands = build_commands(args())

    assert len(commands) == 4
    assert commands[0][1] == 'scripts/sync_m603_p1_atom_dataset.py'
    assert commands[1][1] == 'scripts/check_m603_p1_atom_surface.py'
    assert commands[2][1] == 'scripts/run_m603_p1_native_surface_matrix.py'
    assert commands[3][1] == 'scripts/compile_m603_native_surface_matrix.py'
    assert '--execute' not in commands[0]
    assert commands[3][commands[3].index('--default-split') + 1] == (
        'seen_regression'
    )
    assert commands[3][-2] == '--output-md'
    assert commands[3][-1] == (
        'runs/eval/m603_p1_native_official_beir8_partial_combined_matrix.md'
    )


def test_build_commands_forwards_explicit_split_labels() -> None:
    commands = build_commands(args(
        clean_heldout_datasets='clean_ds',
        compile_datasets='seen_ds,clean_ds',
        default_split='unknown',
        seen_datasets='seen_ds',
    ))
    compile_command = commands[3]

    assert compile_command[compile_command.index('--seen-datasets') + 1] == (
        'seen_ds'
    )
    assert compile_command[
        compile_command.index('--clean-heldout-datasets') + 1
    ] == 'clean_ds'
    assert compile_command[compile_command.index('--default-split') + 1] == (
        'unknown'
    )


def test_build_commands_places_mirror_after_gate() -> None:
    commands = build_commands(args(
        mirror_root='spark-1:/home/huoju/leask/runs/m603_atoms',
    ))

    assert len(commands) == 5
    assert commands[0][1] == 'scripts/sync_m603_p1_atom_dataset.py'
    assert commands[1][1] == 'scripts/check_m603_p1_atom_surface.py'
    assert commands[2][1] == 'scripts/sync_m603_p1_atom_dataset.py'
    assert commands[3][1] == 'scripts/run_m603_p1_native_surface_matrix.py'
    assert commands[4][1] == 'scripts/compile_m603_native_surface_matrix.py'
    assert commands[2][commands[2].index('--source-root') + 1] == 'runs/atoms'
    assert commands[2][commands[2].index('--dest-root') + 1] == (
        'spark-1:/home/huoju/leask/runs/m603_atoms'
    )
    assert '--skip-gate' in commands[2]


def test_sync_command_gets_execute_flag_only_in_execute_mode() -> None:
    commands = build_commands(args(execute=True))

    assert '--execute' in commands[0]
    assert commands[0][0] == sys.executable


def test_dry_run_returns_skipped_results_without_running_commands() -> None:
    payload = run(args())

    assert payload['ok'] is True
    assert payload['execute'] is False
    assert [result['skipped'] for result in payload['results']] == [
        True,
        True,
        True,
        True,
    ]


def test_execute_stops_after_first_failed_command(monkeypatch) -> None:
    calls = []

    def fake_run_command(command, *, execute):
        calls.append(command)
        return {
            'command': command,
            'returncode': 7,
            'stderr': 'failed',
            'stdout': '',
        }

    monkeypatch.setattr(advance_module, 'run_command', fake_run_command)

    payload = run(args(execute=True, mirror_root='spark-1:/remote/atoms'))

    assert payload['ok'] is False
    assert len(calls) == 1
    assert calls[0][1] == 'scripts/sync_m603_p1_atom_dataset.py'
