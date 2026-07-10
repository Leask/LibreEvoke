from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / 'scripts'
    / 'prepare_m1513_official_eval_data.py'
)
SPEC = importlib.util.spec_from_file_location('m1513_official', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PrepareOfficialEvalTest(unittest.TestCase):
    def test_adapts_three_column_qrels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            (source / 'qrels').mkdir(parents=True)
            (source / 'corpus.jsonl').write_text(
                json.dumps(
                    {'_id': 'd1', 'title': 'title', 'text': 'doc'}
                )
                + '\n',
                encoding='utf-8',
            )
            (source / 'queries.jsonl').write_text(
                json.dumps({'_id': 'q1', 'text': 'query'}) + '\n',
                encoding='utf-8',
            )
            (source / 'qrels' / 'test.tsv').write_text(
                'query-id\tcorpus-id\tscore\nq1\td1\t2\n',
                encoding='utf-8',
            )

            result = MODULE.prepare_dataset('tiny', source, root / 'out')

            self.assertEqual(result['queries'], 1)
            self.assertEqual(result['qrel_pairs'], 1)
            self.assertEqual(result['documents'], 1)
            corpus = json.loads(
                (root / 'out/tiny/corpus.jsonl').read_text(
                    encoding='utf-8'
                )
            )
            self.assertEqual(corpus['text'], 'title doc')
            self.assertEqual(
                (root / 'out/tiny/qrels/test.tsv').read_text(
                    encoding='utf-8'
                ),
                'q1\t0\td1\t2\n',
            )


if __name__ == '__main__':
    unittest.main()
