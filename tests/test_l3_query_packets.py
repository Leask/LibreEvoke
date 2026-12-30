"""Synthetic crash and restart checks for the five L3.4 encoder slots."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import l3_query_packets as cp
from l3_query_frame import message
from l3_query_vectors import MEDIA, dense, pin
from l3_stage_wait import save
from l3_supply import require
from l3_supply_run import encode, sha
import test_l3_query_capture as fixture
from test_l3_query_student import isolated
import test_l3_query_vectors as sample


PACKAGE = sha(b'synthetic-package-not-approved-for-Rio')
GUARD = sample.guard
FILE = str(Path(__file__).resolve())
SLOTS = [('fit', 'teacher'), ('depth', 'teacher'), ('depth', 'student'),
         ('general', 'teacher'), ('general', 'student')]


@contextmanager
def study():
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for name in ('logs', 'results'):
            (root / name).mkdir(mode=0o700)
        yield root


def example(panel, kind):
    scope, frozen = fixture.authority(panel)
    if frozen:
        raw, inputs, seal, _ = frozen
        order = cp.IDENTITY['order']
        raw = encode(dict(json.loads(raw), order=order)) + b'\n'
        scope = scope._replace(calibration=sha(raw))
        frozen = (raw, inputs, seal, order)
    slot = SLOTS.index((panel.role, kind))
    job = cp.Job(f'tq34{slot:02d}', PACKAGE, kind, scope)
    return job, frozen, message(*panel[:-1])


def finish(root, job, record, pid, **changes):
    status = dict(run=job.run, supervisor=pid, package=job.package,
                  claim=sha(job.claim()), receipt=record, cause=None, code=0)
    return save(root / 'logs' / (job.run + '.exit.json'), dict(status, **changes))


def wait(root, job, receipt, end, pid, code):
    evidence = dict(run=job.run, supervisor=pid, returncode=code, exit_sha256=end)
    checked = save(root / 'logs' / (job.run + '.wait.json'), evidence)
    return cp.Pins(receipt, end, checked)


def write(root, job, frozen, receive):
    fake = sample.Teacher()
    inputs = (fake, MEDIA, fixture.META)
    with (isolated(), patch.object(cp.teacher, 'teacher_inputs', return_value=inputs) as large,
          patch.object(cp.student, 'student_inputs', return_value=(None, sample.predict)) as small):
        model = root if job.encoder == 'teacher' else None
        receipt = cp.capture(root, job, frozen, receive, GUARD, model=model)
        teacher = int(model is not None)
        require((large.call_count, small.call_count) == (teacher, 1 - teacher), 'Model reuse')
    return receipt


def make(root, *, status=0, **changes):
    job, frozen, raw = example(sample.inputs()[0], 'teacher')
    receipt = write(root, job, frozen, lambda: raw)
    pid = os.getpid()
    end = finish(root, job, receipt, pid, **changes)
    return job, wait(root, job, receipt, end, pid, status)


class Checkpoints(unittest.TestCase):
    def test_scope_before_read(self):
        with study() as root, isolated():
            fit, depth, _ = sample.inputs()
            teacher, _, _ = example(fit, 'teacher')
            job, frozen, _ = example(depth, 'teacher')
            read = Mock(side_effect=AssertionError('Opened input'))
            for trial, approval in (
                    (teacher._replace(encoder='student'), None),
                    (job, None), (job, (*frozen[:3], 'b' * 64)),
                    (job._replace(run='../tq3400'), frozen)):
                with self.assertRaises(ValueError):
                    write(root, trial, approval, read)
            self.assertFalse(list((root / 'results').iterdir()))
            read.assert_not_called()

    def test_crash_after_payload(self):
        with study() as root:
            job, frozen, raw = example(sample.inputs()[0], 'teacher')
            original = cp._write

            def stop(path, data):
                original(path, data)
                if path.name == cp.BODY:
                    raise RuntimeError('Interrupted')

            with patch.object(cp, '_write', stop), self.assertRaisesRegex(RuntimeError, 'Interrupted'):
                write(root, job, frozen, lambda: raw)
            self.assertEqual({p.name for p in job.folder(root).iterdir()}, {cp.BODY, cp.CLAIM})
            read = Mock(side_effect=AssertionError('Read twice'))
            for fresh in (job, job._replace(run='tq3455', package='7' * 64)):
                with self.assertRaises(FileExistsError):
                    write(root, fresh, frozen, read)
            read.assert_not_called()

    def test_failure_even_with_complete_bytes(self):
        for changes in (dict(status=5), dict(code=1), dict(cause='error'),
                        dict(package='8' * 64), dict(claim='9' * 64),
                        dict(code=False), dict(supervisor=0)):
            with self.subTest(changes=changes), study() as root, isolated():
                job, pins = make(root, **changes)
                with patch.object(cp, '_read', side_effect=AssertionError('Read payload')):
                    with self.assertRaises(ValueError):
                        cp.recover(root, job, None, pins, GUARD)

    def test_wrong_external_pin_or_missing_wait(self):
        with study() as root, isolated():
            job, pins = make(root)
            for i in range(3):
                bad = cp.Pins(*(p if j != i else 'c' * 64 for j, p in enumerate(pins)))
                with self.assertRaises(ValueError):
                    cp.recover(root, job, None, bad, GUARD)
            (root / 'logs' / (job.run + '.wait.json')).unlink()
            with self.assertRaises(ValueError):
                cp.recover(root, job, None, pins, GUARD)

    def test_no_extra_or_public_file(self):
        with study() as root, isolated():
            job, pins = make(root)
            folder = job.folder(root)
            receipt = folder / cp.RECORD
            new = folder / 'raw'
            new.touch()
            with self.assertRaisesRegex(ValueError, 'inventory'):
                cp.recover(root, job, None, pins, GUARD)
            new.unlink()
            receipt.chmod(0o644)
            with self.assertRaisesRegex(ValueError, 'Private'):
                cp.recover(root, job, None, pins, GUARD)
            receipt.chmod(0o600)
            os.link(receipt, root / 'elsewhere')
            with self.assertRaisesRegex(ValueError, 'Private'):
                cp.recover(root, job, None, pins, GUARD)
            receipt.unlink()
            receipt.symlink_to(root / 'elsewhere')
            with self.assertRaisesRegex(ValueError, 'Private'):
                cp.recover(root, job, None, pins, GUARD)

    def test_damaged_or_trailing_bytes(self):
        with study() as root, isolated():
            job, pins = make(root)
            folder = job.folder(root)
            for name in (cp.CLAIM, cp.RECORD, cp.BODY):
                path = folder / name
                with path.open('r+b') as f:
                    old = f.read(1)
                    f.seek(0)
                    f.write(bytes([old[0] ^ 1]))
                    f.flush()
                    with self.assertRaises(ValueError):
                        cp.recover(root, job, None, pins, GUARD)
                    f.seek(0)
                    f.write(old)
            self.assertEqual(len(cp.recover(root, job, None, pins, GUARD).body), job.size())
            with (folder / cp.BODY).open('ab') as f:
                f.write(b'0')
            with self.assertRaisesRegex(ValueError, 'Private'):
                cp.recover(root, job, None, pins, GUARD)

    def test_provider_order_identity(self):
        with study() as root, isolated():
            job, pins = make(root)
            altered = job._replace(scope=job.scope._replace(source='a' * 64))
            with patch.object(cp, '_read', side_effect=AssertionError('Read payload')):
                with self.assertRaisesRegex(ValueError, 'Terminal lineage'):
                    cp.recover(root, altered, None, pins, GUARD)
            path = job.folder(root) / cp.BODY
            with path.open('r+b') as out:
                out.truncate(job.size() - 1)
            with self.assertRaisesRegex(ValueError, 'Private packet file'):
                cp.recover(root, job, None, pins, GUARD)

    def test_reader_no_model(self):
        with study() as root, isolated():
            job, pins = make(root)
            with patch.object(cp.teacher, 'teacher_inputs', side_effect=AssertionError('GPU')):
                data = cp.recover(root, job, None, pins, GUARD)
                panel = sample.inputs()[0]
                value, _ = cp.teacher.verify(job.scope, panel, *data, GUARD)
                self.assertEqual(pin(value), pin(dense(panel, sample.Teacher(), MEDIA, GUARD)))


def child(mode, root, payload, status=0):
    cmd = [sys.executable, '-B', FILE, mode, str(root)]
    start = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        output, _ = p.communicate(payload, timeout=180)
        require(p.returncode == status and time.monotonic() - start < 180, 'Child failed')
    return json.loads(output), p.pid


def subprocess_main(mode, root):
    require((root / 'synthetic-only').read_bytes() == PACKAGE.encode(), 'Test folder')
    started = time.monotonic()
    control = json.loads(sys.stdin.buffer.readline())
    if mode == 'review':
        result = review(root, control)
    else:
        run, package, encoder, scope = control['job']
        job = cp.Job(run, package, encoder, cp.teacher.Scope(*scope))
        require(job.package == PACKAGE, 'Synthetic')
        if mode == 'worker':
            frozen = control['frozen']
            if frozen:
                frozen = (frozen[0].encode(), *frozen[1:])
            load = Mock(side_effect=sys.stdin.buffer.read)
            result = dict(receipt=write(root, job, frozen, load))
            load.assert_called_once_with()
        else:
            require(mode == 'supervisor', 'Mode')
            body = encode(control) + b'\n' + sys.stdin.buffer.read()
            result, _ = child('worker', root, body)
            result['worker_peak'] = result['peak_bytes']
            result['end'] = finish(root, job, result['receipt'], os.getpid())
    require('torch' not in sys.modules and 'transformers' not in sys.modules, 'Real loader')
    result.update(peak_bytes=GUARD(), seconds=time.monotonic() - started)
    print(json.dumps(result, sort_keys=True))
    if mode == 'supervisor' and control['fail']:
        sys.exit(5)


def prior(name, expected):
    raw = (Path(FILE).parents[1] / 'docs/research-sae/reports' / name).read_bytes()
    require(sha(raw) == expected, 'Prior rehearsal identity')
    return json.loads(raw)


def review(root, control):
    vectors = prior('l3-4-queries.json',
                    'c702a4c4d799c0857f011e910e39a15a6ca9d1468dcd5e7bac57dbdfbf7ddb98')
    old = prior('l3-4-student.json',
                'fadaabd9321850aa22fe2b6ac2362b5199141dd691c3e2168ea24b09ad55708b')
    expected = vectors['synthetic']['roles']
    joined_pins = old['matrix_replay']['original_diagonal_inputs']['roles']
    summary, digests = {}, {}
    with (isolated(), patch.object(cp.student, 'student_inputs', side_effect=AssertionError),
          patch.object(cp.teacher, 'teacher_inputs', side_effect=AssertionError),
          patch.object(sample, 'predict', side_effect=AssertionError),
          patch.object(sample.Teacher, 'encode', side_effect=AssertionError)):
        for panel in sample.inputs():
            job, frozen, text = example(panel, 'teacher')
            teacher = cp.recover(root, job, frozen, cp.Pins(*control[job.run]), GUARD)
            role = panel.role
            if role == 'fit':
                new = cp.fit.read(job.scope, lambda: text)
                actual, _ = cp.teacher.verify(job.scope, new, *teacher, GUARD)
            else:
                writer, _, _ = example(panel, 'student')
                packet = cp.recover(root, writer, frozen, cp.Pins(*control[writer.run]), GUARD)

                def source():
                    return cp.source.read(job.scope, frozen, lambda: text)

                joined, _ = cp.student.receive(root, job.scope, frozen, source, packet, teacher, GUARD)
                require(joined.topics == panel.topics
                        and pin(joined.student) == expected[role]['student'], 'Student drift')
                digests[role] = joined.digest()
                require(digests[role] == joined_pins[role]['identity'], 'Placement drift')
                summary[role + '_student'] = pin(joined.student)
                actual = joined.teacher
            require(pin(actual) == expected[role]['dense'], 'Teacher drift')
            summary[role + '_teacher'] = pin(actual)
    return dict(features=summary, identities=digests)


def produce(root, panel, kind, *, fail=False):
    job, frozen, raw = example(panel, kind)
    if frozen:
        frozen = (frozen[0].decode(), *frozen[1:])
    payload = encode(dict(job=job, frozen=frozen, fail=fail)) + b'\n' + raw
    code = 5 if fail else 0
    result, pid = child('supervisor', root, payload, code)
    proof = wait(root, job, result['receipt'], result['end'], pid, code)
    return job, proof, result


def rehearse():
    panels = {x.role: x for x in sample.inputs()}
    start = time.monotonic()
    with study() as root:
        (root / 'synthetic-only').write_bytes(PACKAGE.encode())
        cases = {}
        for role, kind in SLOTS:
            job, proof, report = produce(root, panels[role], kind)
            folder = job.folder(root)
            require((folder / cp.BODY).stat().st_size == job.size(), 'File length')
            cases[job.run] = dict(role=role, kind=kind, pins=proof, bytes=job.size(),
                                  record_bytes=(folder / cp.RECORD).stat().st_size,
                                  claim_bytes=(folder / cp.CLAIM).stat().st_size,
                                  worker_peak=report['worker_peak'], peak_bytes=report['peak_bytes'],
                                  seconds=report['seconds'])
        payload = encode({k: v['pins'] for k, v in cases.items()}) + b'\n'
        reviews = [child('review', root, payload)[0] for _ in range(2)]
        require(reviews[0]['features'] == reviews[1]['features'], 'Reader replay')
    with study() as root:
        (root / 'synthetic-only').write_bytes(PACKAGE.encode())
        job, proof, _ = produce(root, panels['fit'], 'teacher', fail=True)
        try:
            cp.recover(root, job, None, proof, GUARD)
        except ValueError as e:
            require(str(e) == 'Wait evidence', 'Wrong rejection')
        else:
            raise AssertionError('Accepted failed supervisor')
    return dict(slots=cases, reviews=reviews, refused_supervisor_code=5,
                total_bytes=sum(v['bytes'] for v in cases.values()),
                seconds=time.monotonic() - start, peak_bytes=GUARD())


if __name__ == '__main__':
    if len(sys.argv) == 1:
        print(json.dumps(rehearse(), sort_keys=True))
    else:
        subprocess_main(sys.argv[1], Path(sys.argv[2]))
