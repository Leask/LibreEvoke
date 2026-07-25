#!/usr/bin/env python3
"""Generate a function-only PostgreSQL extension upgrade from install SQL."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable


UPGRADE_PREFIXES = (
    'CREATE FUNCTION ',
    'COMMENT ON FUNCTION ',
    'GRANT ',
    'REVOKE ',
    'ALTER FUNCTION ',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-sql', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--from-version', required=True)
    parser.add_argument('--to-version', required=True)
    return parser.parse_args()


def dollar_tag_at(text: str, offset: int) -> str | None:
    if text[offset] != '$':
        return None
    end = text.find('$', offset + 1)
    if end < 0:
        return None
    tag = text[offset:end + 1]
    body = tag[1:-1]
    if body and not (
        (body[0].isalpha() or body[0] == '_')
        and all(character.isalnum() or character == '_' for character in body)
    ):
        return None
    return tag


def split_statements(text: str) -> list[str]:
    statements: list[str] = []
    start = 0
    offset = 0
    single_quote = False
    double_quote = False
    line_comment = False
    block_comment_depth = 0
    dollar_tag: str | None = None

    while offset < len(text):
        if line_comment:
            if text[offset] == '\n':
                line_comment = False
            offset += 1
            continue
        if block_comment_depth:
            if text.startswith('/*', offset):
                block_comment_depth += 1
                offset += 2
            elif text.startswith('*/', offset):
                block_comment_depth -= 1
                offset += 2
            else:
                offset += 1
            continue
        if dollar_tag is not None:
            if text.startswith(dollar_tag, offset):
                offset += len(dollar_tag)
                dollar_tag = None
            else:
                offset += 1
            continue
        if single_quote:
            if text.startswith("''", offset):
                offset += 2
            elif text[offset] == "'":
                single_quote = False
                offset += 1
            else:
                offset += 1
            continue
        if double_quote:
            if text.startswith('""', offset):
                offset += 2
            elif text[offset] == '"':
                double_quote = False
                offset += 1
            else:
                offset += 1
            continue

        if text.startswith('--', offset):
            line_comment = True
            offset += 2
            continue
        if text.startswith('/*', offset):
            block_comment_depth = 1
            offset += 2
            continue
        if text[offset] == "'":
            single_quote = True
            offset += 1
            continue
        if text[offset] == '"':
            double_quote = True
            offset += 1
            continue
        if text[offset] == '$':
            tag = dollar_tag_at(text, offset)
            if tag is not None:
                dollar_tag = tag
                offset += len(tag)
                continue
        if text[offset] == ';':
            statement = text[start:offset + 1].strip()
            if statement:
                statements.append(statement)
            start = offset + 1
        offset += 1

    remainder = text[start:].strip()
    if remainder:
        statements.append(remainder)
    if single_quote or double_quote or block_comment_depth or dollar_tag:
        raise ValueError('install SQL contains an unterminated construct')
    return statements


def is_function_acl(statement: str) -> bool:
    upper = statement.upper()
    return (
        upper.startswith(('GRANT ', 'REVOKE '))
        and re.search(r'\bON\s+FUNCTION\b', upper) is not None
    )


def strip_leading_comments(statement: str) -> str:
    offset = 0
    while offset < len(statement):
        while offset < len(statement) and statement[offset].isspace():
            offset += 1
        if statement.startswith('--', offset):
            newline = statement.find('\n', offset + 2)
            if newline < 0:
                return ''
            offset = newline + 1
            continue
        if statement.startswith('/*', offset):
            depth = 1
            offset += 2
            while offset < len(statement) and depth:
                if statement.startswith('/*', offset):
                    depth += 1
                    offset += 2
                elif statement.startswith('*/', offset):
                    depth -= 1
                    offset += 2
                else:
                    offset += 1
            if depth:
                raise ValueError('statement has an unterminated block comment')
            continue
        break
    return statement[offset:].lstrip()


def upgrade_statements(statements: Iterable[str]) -> list[str]:
    selected: list[str] = []
    for statement in statements:
        stripped = strip_leading_comments(statement)
        upper = stripped.upper()
        if upper.startswith('CREATE FUNCTION '):
            selected.append(
                stripped.replace(
                    'CREATE FUNCTION ',
                    'CREATE OR REPLACE FUNCTION ',
                    1,
                ),
            )
        elif upper.startswith('COMMENT ON FUNCTION '):
            selected.append(stripped)
        elif upper.startswith('ALTER FUNCTION '):
            selected.append(stripped)
        elif is_function_acl(stripped):
            selected.append(stripped)
    return selected


def render_upgrade(
    install_sql: Path,
    from_version: str,
    to_version: str,
) -> str:
    statements = split_statements(install_sql.read_text(encoding='utf-8'))
    selected = upgrade_statements(statements)
    if not selected:
        raise ValueError('install SQL has no function catalog statements')
    header = (
        f'-- ii42 {from_version} -> {to_version}\n'
        '-- Function-only catalog reconciliation. Physical index generations\n'
        '-- and relation-owned payloads are not modified by this upgrade.\n\n'
    )
    return header + '\n\n'.join(selected) + '\n'


def main() -> int:
    args = parse_args()
    if args.from_version == args.to_version:
        raise ValueError('from and to versions must differ')
    rendered = render_upgrade(
        args.install_sql,
        args.from_version,
        args.to_version,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding='utf-8')
    print(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
