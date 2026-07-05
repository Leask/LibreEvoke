import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path('scripts/merge_p1_atom_jsonl_shards.py')


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def atom_row(row_id: str) -> dict:
    return {
        'atom_ids': [1, 2],
        'atom_impacts': [0.5, 0.25],
        'atom_sources': [1, 1],
        'id': row_id,
    }


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=False,
        text=True,
        capture_output=True,
    )


def test_merge_contiguous_shards(tmp_path: Path) -> None:
    source = tmp_path / 'documents.jsonl'
    source.write_text('{}\n{}\n{}\n', encoding='utf-8')
    shard_a = tmp_path / 'documents.p1_atoms.s1.jsonl'
    shard_b = tmp_path / 'documents.p1_atoms.s2.jsonl'
    output = tmp_path / 'documents.p1_atoms.jsonl'
    write_jsonl(shard_a, [atom_row('d1'), atom_row('d2')])
    write_jsonl(shard_b, [atom_row('d3')])

    result = run_script(
        '--source-jsonl',
        str(source),
        '--output',
        str(output),
        '--shard',
        f'1:2:{shard_a}',
        '--shard',
        f'3:0:{shard_b}',
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['rows'] == 3
    assert output.read_text(encoding='utf-8').count('\n') == 3


def test_merge_rejects_non_contiguous_shards(tmp_path: Path) -> None:
    source = tmp_path / 'documents.jsonl'
    source.write_text('{}\n{}\n{}\n', encoding='utf-8')
    shard = tmp_path / 'documents.p1_atoms.s2.jsonl'
    output = tmp_path / 'documents.p1_atoms.jsonl'
    write_jsonl(shard, [atom_row('d2'), atom_row('d3')])

    result = run_script(
        '--source-jsonl',
        str(source),
        '--output',
        str(output),
        '--shard',
        f'2:3:{shard}',
    )

    assert result.returncode != 0
    assert 'non-contiguous shard range' in result.stderr
    assert not output.exists()


def test_merge_rejects_row_count_mismatch(tmp_path: Path) -> None:
    source = tmp_path / 'documents.jsonl'
    source.write_text('{}\n{}\n{}\n', encoding='utf-8')
    shard = tmp_path / 'documents.p1_atoms.s1.jsonl'
    output = tmp_path / 'documents.p1_atoms.jsonl'
    write_jsonl(shard, [atom_row('d1')])

    result = run_script(
        '--source-jsonl',
        str(source),
        '--output',
        str(output),
        '--shard',
        f'1:2:{shard}',
    )

    assert result.returncode != 0
    assert 'shard row count mismatch' in result.stderr
    assert not output.exists()
