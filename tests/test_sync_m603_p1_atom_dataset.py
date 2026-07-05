import argparse

from scripts.sync_m603_p1_atom_dataset import (
    build_gate_command,
    build_rsync_command,
    is_local_root,
    join_rsync_root,
)


def args(**overrides):
    defaults = {
        'check_script': 'scripts/check_m603_p1_atom_surface.py',
        'dataset': 'cqadupstack',
        'dest_root': 'runs/m603_atoms',
        'execute': False,
        'row_counts_json': None,
        'skip_gate': False,
        'source_root': (
            'spark-2:/home/huoju/leask/runs/'
            'ii42-m603-p1-product-atoms-official-beir8-spark2-v1'
        ),
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_join_rsync_root_handles_remote_and_local_roots() -> None:
    assert join_rsync_root('spark-2:/tmp/root', 'demo') == (
        'spark-2:/tmp/root/demo/'
    )
    assert join_rsync_root('/tmp/root', 'demo') == '/tmp/root/demo/'
    assert join_rsync_root('runs/root', 'demo') == 'runs/root/demo/'


def test_build_rsync_command_defaults_to_dry_run() -> None:
    command = build_rsync_command(args())

    assert command[:5] == [
        'rsync',
        '-az',
        '--partial',
        '--append-verify',
        '--dry-run',
    ]
    assert command[-2].endswith('/cqadupstack/')
    assert command[-1] == 'runs/m603_atoms/cqadupstack/'


def test_build_rsync_command_execute_omits_dry_run() -> None:
    command = build_rsync_command(args(execute=True))

    assert '--dry-run' not in command
    assert command[-2].startswith('spark-2:')
    assert command[-1] == 'runs/m603_atoms/cqadupstack/'


def test_gate_command_only_for_local_destinations() -> None:
    local_command = build_gate_command(args(
        dest_root='runs/m603_atoms',
        row_counts_json='rows.json',
    ))
    remote_command = build_gate_command(args(
        dest_root='spark-1:/home/huoju/leask/runs/m603_atoms',
        row_counts_json='rows.json',
    ))

    assert is_local_root('runs/m603_atoms') is True
    assert is_local_root('/tmp/m603_atoms') is True
    assert is_local_root('spark-1:/tmp/m603_atoms') is False
    assert local_command is not None
    assert '--fail-if-not-ready' in local_command
    assert 'rows.json' in local_command
    assert remote_command is None
