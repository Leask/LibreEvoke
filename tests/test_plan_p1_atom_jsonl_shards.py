import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path('scripts/plan_p1_atom_jsonl_shards.py')


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=False,
        text=True,
        capture_output=True,
    )


def test_plan_shards_for_dataset(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    (source / 'documents.jsonl').write_text(
        ''.join('{}\n' for _ in range(5)),
        encoding='utf-8',
    )
    (source / 'queries.jsonl').write_text('{}\n{}\n', encoding='utf-8')
    atom_root = tmp_path / 'atoms'

    result = run_script(
        '--source-root',
        str(tmp_path / 'src'),
        '--atom-root',
        str(atom_root),
        '--datasets',
        'demo',
        '--rows-per-shard',
        '2',
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['datasets'] == ['demo']
    unit = payload['units'][0]
    docs = next(split for split in unit['splits'] if split['split'] == 'documents')
    queries = next(split for split in unit['splits'] if split['split'] == 'queries')
    assert docs['shard_count'] == 3
    assert [item['expected_rows'] for item in docs['shards']] == [2, 2, 1]
    assert docs['shards'][0]['label'] == 'documents_000000001_000000002'
    assert 'DOCUMENT_LINE_START=1' in docs['shards'][0]['command']
    assert 'DOCUMENT_LINE_END=2' in docs['shards'][0]['command']
    assert 'RUN_DOCUMENTS=1' in docs['shards'][0]['command']
    assert 'RUN_QUERIES=0' in docs['shards'][0]['command']
    assert '--shard' in docs['merge_command']
    assert 'documents.p1_atoms.jsonl' in docs['merge_command']
    assert queries['shard_count'] == 1
    assert 'QUERY_LINE_START=1' in queries['shards'][0]['command']
    assert 'RUN_DOCUMENTS=0' in queries['shards'][0]['command']
    assert 'RUN_QUERIES=1' in queries['shards'][0]['command']


def test_plan_can_write_output_json(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    (source / 'documents.jsonl').write_text('{}\n', encoding='utf-8')
    output = tmp_path / 'plan.json'

    result = run_script(
        '--source-root',
        str(tmp_path / 'src'),
        '--output-json',
        str(output),
        '--rows-per-shard',
        '10',
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(output)
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['manifest']['schema'] == 'm603_p1_atom_shard_plan_v1'
    assert payload['units'][0]['dataset'] == 'demo'


def test_plan_can_use_row_count_overrides(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    (source / 'documents.jsonl').write_text('not-jsonl-without-newline', encoding='utf-8')
    counts = tmp_path / 'counts.json'
    counts.write_text(
        json.dumps({'demo': {'documents': 5}}),
        encoding='utf-8',
    )

    result = run_script(
        '--source-root',
        str(tmp_path / 'src'),
        '--datasets',
        'demo',
        '--rows-per-shard',
        '2',
        '--row-counts-json',
        str(counts),
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    docs = payload['units'][0]['splits'][0]
    assert docs['total_rows'] == 5
    assert docs['shard_count'] == 3
    assert [item['expected_rows'] for item in docs['shards']] == [2, 2, 1]
