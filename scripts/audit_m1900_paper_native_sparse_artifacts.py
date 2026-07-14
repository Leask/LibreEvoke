#!/usr/bin/env python3
"""Audit paper-native learned-sparse artifacts before M1901 training."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


SCHEMA = 'm1900_paper_native_sparse_artifacts_v1'
SAE_SPLADE_COMMIT = '2056602254ef8ab2162e1f7424a570596b448f71'
SAE_SPLADE_HASHES = {
    'pyproject.toml': (
        'edbdbe621d730f2747b2bd6942cd6eddb9df2c63aede0771356f9ac44c08502b'
    ),
    'uv.lock': (
        '414021e89749c0705d7287ba65ae089917cdd94e76d0bd0140dcc2ae0ea97caa'
    ),
}
LICENSE_NAMES = (
    'LICENSE',
    'LICENSE.md',
    'LICENSE.txt',
    'COPYING',
)


@dataclass(frozen=True)
class RouteArtifact:
    name: str
    paper: str
    code: str | None
    checkpoint: str | None
    explicit_license: str | None
    role: str


ROUTES = (
    RouteArtifact(
        name='OpenSearch sparse v2',
        paper='https://arxiv.org/abs/2411.04403',
        code='https://github.com/opensearch-project/neural-sparse-search-plugin',
        checkpoint=(
            'opensearch-project/'
            'opensearch-neural-sparse-encoding-v2-distill'
        ),
        explicit_license='Apache-2.0',
        role='frozen_product_control',
    ),
    RouteArtifact(
        name='SPLADE-v3',
        paper='https://arxiv.org/abs/2403.06789',
        code='https://github.com/naver/splade',
        checkpoint='naver/splade-v3',
        explicit_license='CC-BY-NC-SA-4.0',
        role='mature_quality_control',
    ),
    RouteArtifact(
        name='OpenSearch sparse doc v3 GTE',
        paper='https://arxiv.org/abs/2504.14839',
        code=(
            'https://github.com/zhichao-aws/'
            'opensearch-sparse-model-tuning-sample'
        ),
        checkpoint=(
            'opensearch-project/'
            'opensearch-neural-sparse-encoding-doc-v3-gte'
        ),
        explicit_license='Apache-2.0',
        role='product_quality_control_seen_beir_rows',
    ),
    RouteArtifact(
        name='SAE-SPLADE',
        paper='https://arxiv.org/abs/2604.21511',
        code='https://github.com/yzong12138/sae_splade',
        checkpoint=None,
        explicit_license=None,
        role='paired_mechanism_candidate',
    ),
    RouteArtifact(
        name='LACONIC',
        paper='https://arxiv.org/abs/2601.01684',
        code='https://github.com/zhichaoxu-shufe/laconic-sparse-retrieval',
        checkpoint='utahnlp/laconic-1b',
        explicit_license=None,
        role='scaling_reference',
    ),
    RouteArtifact(
        name='SPLARE',
        paper='https://arxiv.org/abs/2603.13277',
        code=None,
        checkpoint=None,
        explicit_license=None,
        role='architecture_reference',
    ),
    RouteArtifact(
        name='Latent Terms',
        paper='https://arxiv.org/abs/2605.29384',
        code=None,
        checkpoint=None,
        explicit_license=None,
        role='unsupervised_latent_engine_candidate',
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sae-splade-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ['git', '-C', str(root), 'rev-parse', 'HEAD'],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def find_license(root: Path) -> str | None:
    for name in LICENSE_NAMES:
        path = root / name
        if path.is_file():
            return name
    return None


def audit_sae_splade(root: Path) -> dict[str, Any]:
    required = (
        'pyproject.toml',
        'uv.lock',
        'src/sae/model.py',
        'src/sae/hooks.py',
        'src/letor/trainer.py',
        'src/experiments/sae_splade/base/debug.yaml',
        'src/experiments/sae_splade/base/experiment.py',
    )
    revision = git_revision(root)
    file_hashes = {
        name: sha256(root / name) if (root / name).is_file() else None
        for name in SAE_SPLADE_HASHES
    }
    checks = {
        'root_exists': root.is_dir(),
        'revision_matches': revision == SAE_SPLADE_COMMIT,
        'required_files_present': all((root / path).is_file() for path in required),
        'dependency_hashes_match': all(
            file_hashes[name] == expected
            for name, expected in SAE_SPLADE_HASHES.items()
        ),
    }
    license_name = find_license(root)
    return {
        'root': str(root.resolve()),
        'revision': revision,
        'expected_revision': SAE_SPLADE_COMMIT,
        'file_hashes': file_hashes,
        'expected_hashes': SAE_SPLADE_HASHES,
        'required_files': list(required),
        'license_file': license_name,
        'checks': checks,
        'research_mechanism_pass': all(checks.values()),
        'product_adoption_pass': all(checks.values()) and license_name is not None,
    }


def render(payload: dict[str, Any]) -> str:
    audit = payload['sae_splade_audit']
    lines = [
        '# M1900 Paper-Native Learned-Sparse Artifact Audit',
        '',
        f"Research mechanism: **{'PASS' if audit['research_mechanism_pass'] else 'FAIL'}**",
        '',
        f"Product adoption: **{'PASS' if audit['product_adoption_pass'] else 'BLOCKED'}**",
        '',
        '## SAE-SPLADE Pin',
        '',
        f"- revision: `{audit['revision']}`",
        f"- explicit license file: `{audit['license_file']}`",
        '',
        '| Check | Result |',
        '| --- | --- |',
    ]
    for name, passed in audit['checks'].items():
        lines.append(f"| `{name}` | `{'pass' if passed else 'fail'}` |")
    lines.extend([
        '',
        '## Route Matrix',
        '',
        '| Route | Code | Checkpoint | License | M1900 role |',
        '| --- | --- | --- | --- | --- |',
    ])
    for route in payload['routes']:
        lines.append(
            f"| {route['name']} | {'yes' if route['code'] else 'no'} | "
            f"{'yes' if route['checkpoint'] else 'no'} | "
            f"{route['explicit_license'] or 'not established'} | "
            f"`{route['role']}` |"
        )
    lines.extend([
        '',
        'SAE-SPLADE is authorized only as a pinned research mechanism source.',
        'A compatible explicit license is required before product code reuse.',
        '',
    ])
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payload = {
        'schema': SCHEMA,
        'sae_splade_audit': audit_sae_splade(args.sae_splade_root),
        'routes': [asdict(route) for route in ROUTES],
    }
    (args.output_dir / 'm1900-artifact-audit.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'm1900-artifact-audit.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    if not payload['sae_splade_audit']['research_mechanism_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
