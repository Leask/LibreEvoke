import os
import subprocess
from pathlib import Path


SCRIPT = Path('scripts/run_m603_p1_product_atoms_spark.sh')


def run_script(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env.update(env)
    return subprocess.run(
        ['bash', str(SCRIPT)],
        check=False,
        text=True,
        capture_output=True,
        env=merged_env,
    )


def test_empty_shard_skips_without_encoder(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    source.mkdir(parents=True)
    (source / 'documents.jsonl').write_text('{}\n{}\n', encoding='utf-8')
    compiler = tmp_path / 'compiler.pt'
    compiler.write_bytes(b'placeholder')
    out_root = tmp_path / 'out'

    result = run_script({
        'ATOM_ROOT': str(out_root),
        'COMPILER_CHECKPOINT': str(compiler),
        'DATASETS': 'demo',
        'DOCUMENT_LINE_END': '12',
        'DOCUMENT_LINE_START': '10',
        'RUN_DOCUMENTS': '1',
        'RUN_QUERIES': '0',
        'SHARD_LABEL': 'empty',
        'SOURCE_ROOT': str(tmp_path / 'src'),
    })

    assert result.returncode == 0, result.stderr
    assert 'empty shard demo documents; skip' in result.stdout
    assert not (out_root / 'demo' / 'documents.p1_atoms.empty.jsonl').exists()
    log_path = out_root / 'logs' / 'demo_documents_empty.log'
    assert log_path.read_text(encoding='utf-8').strip().endswith('skip')


def test_complete_shard_skip_uses_range_count(tmp_path: Path) -> None:
    source = tmp_path / 'src' / 'demo'
    atom_dir = tmp_path / 'out' / 'demo'
    source.mkdir(parents=True)
    atom_dir.mkdir(parents=True)
    (source / 'documents.jsonl').write_text('{}\n{}\n{}\n{}\n', encoding='utf-8')
    compiler = tmp_path / 'compiler.pt'
    compiler.write_bytes(b'placeholder')
    shard = atom_dir / 'documents.p1_atoms.s1.jsonl'
    shard.write_text('{"id":"d2"}\n{"id":"d3"}\n', encoding='utf-8')

    result = run_script({
        'ATOM_ROOT': str(tmp_path / 'out'),
        'COMPILER_CHECKPOINT': str(compiler),
        'DATASETS': 'demo',
        'DOCUMENT_LINE_END': '3',
        'DOCUMENT_LINE_START': '2',
        'RUN_DOCUMENTS': '1',
        'RUN_QUERIES': '0',
        'SHARD_LABEL': 's1',
        'SOURCE_ROOT': str(tmp_path / 'src'),
    })

    assert result.returncode == 0, result.stderr
    assert 'complete' in result.stdout
    assert 'documents.p1_atoms.s1.jsonl; skip' in result.stdout
