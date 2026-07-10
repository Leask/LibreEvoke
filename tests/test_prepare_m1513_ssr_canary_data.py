from __future__ import annotations

import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'prepare_m1513_ssr_canary_data.py'
)
SPEC = importlib.util.spec_from_file_location('m1513_data', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PrepareM1513DataTest(unittest.TestCase):
    def test_parser_accepts_stage_specific_experiment(self) -> None:
        argv = [
            'prepare',
            '--corpus-path',
            'corpus.jsonl',
            '--queries-path',
            'queries.jsonl',
            '--output-dir',
            'output',
            '--experiment',
            'M1513-S2',
        ]
        with mock.patch('sys.argv', argv):
            args = MODULE.parse_args()

        self.assertEqual(args.experiment, 'M1513-S2')

    def test_collect_and_materialize_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'hard.jsonl.gz'
            rows = [
                {
                    'qid': index,
                    'pos': [index + 10],
                    'neg': {'bm25': [index + 10, index + 20]},
                }
                for index in range(4)
            ]
            with gzip.open(source, 'wt', encoding='utf-8') as stream:
                for row in rows:
                    stream.write(json.dumps(row) + '\n')

            candidates = MODULE.collect_candidates(str(source), 4)
            self.assertEqual(len(candidates), 4)
            self.assertEqual(candidates[0]['negative_id'], '20')
            queries = {str(index): f'query {index}' for index in range(4)}
            documents = {
                str(index): f'document {index}'
                for index in range(10, 24)
            }
            first = MODULE.materialize_records(
                candidates,
                queries,
                documents,
                1513,
            )
            second = MODULE.materialize_records(
                candidates,
                queries,
                documents,
                1513,
            )

            self.assertEqual(first, second)
            self.assertEqual(len(first), 4)
            self.assertEqual(
                first[0]['negatives'][0]['source'],
                'hf_bm25_1k_rank0',
            )


if __name__ == '__main__':
    unittest.main()
