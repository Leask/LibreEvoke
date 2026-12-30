"""Pure control-flow checks; never launch or wait on a real task."""

import unittest
from unittest.mock import call, patch

import l2_projection_chain as chain


class HandoffTest(unittest.TestCase):
    def test_pending(self):
        with patch('pathlib.Path.exists', side_effect=[False, True, False, False]), patch.object(chain, 'read') as r:
            self.assertFalse(chain.finished())
            r.assert_not_called()

    def test_failed(self):
        with patch('pathlib.Path.exists', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                chain.finished()

    def test_parent(self):
        with patch('pathlib.Path.exists', side_effect=[False, True, False, True]):
            with patch.object(chain, 'read', side_effect=[('first', {}), ('second', {'parent': 'other'})]):
                with self.assertRaisesRegex(RuntimeError, 'predecessor'):
                    chain.finished()

    def test_wait(self):
        with patch('time.sleep') as pause:
            pending = iter([False, False, True])
            chain.wait_until(lambda: next(pending), 300, 90)
            self.assertEqual(pause.call_args_list, [call(90), call(90)])

    def test_timeout(self):
        with self.assertRaisesRegex(RuntimeError, 'wait limit'):
            chain.wait_until(lambda: False, 0, 1)

    def test_busy(self):
        with patch('pathlib.Path.read_text', return_value='MemAvailable: 50000000 kB'):
            with patch('pathlib.Path.open'), patch('fcntl.flock', side_effect=BlockingIOError):
                with patch('subprocess.check_output') as smi:
                    with patch('shutil.disk_usage', return_value=type('D', (), {'free': 500 * 2 ** 30})):
                        self.assertFalse(chain.resources(True))
                        smi.assert_not_called()
