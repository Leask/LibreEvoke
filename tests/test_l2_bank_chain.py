"""Already-complete and failed parent handling, no GPU or file writes."""

import unittest
from unittest.mock import patch

from l2_bank_chain import wait


class TestWait(unittest.TestCase):
    @patch('l2_bank_chain.digest', return_value='abc')
    @patch('l2_bank_chain.read', return_value={'receipt': 'abc'})
    @patch('l2_bank_chain.Path.exists', return_value=False)
    @patch('l2_bank_chain.Path.is_file', return_value=True)
    def test_terminal(self, is_file, exists, read, digest):
        self.assertEqual(wait('u01', 0).name, 'u01')
        digest.return_value = 'def'
        with self.assertRaises(ValueError):
            wait('u01', 0)
        exists.return_value = True
        digest.return_value = 'abc'
        with self.assertRaises(ValueError):
            wait('u01', 0)


if __name__ == '__main__':
    unittest.main()
