"""One reviewed Rio job per invocation, outside the two immutable packages."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ACCEPT = '7836e28cc2100247b90cd3c7805b8962980e4f93af1dd11905601c778ed401d3'
DENSE = '80ab2b1d7198ff6c756bc4dcf772509b20933e252a6c4b4ad524bd2f513506aa'
CENSUS = 'f5b7fe5d423eea90f3d3d688f6f8e7b09f56c05c4f0ba8e2e78da3f58132ad8a'
LEXICAL = 'fe5d1d7459ec435187fb1d7440d866b298f9d9ffb6c853b0c45a366de7270e75'
REFERENCE = '563a539dbcf20e2642b1932e0e4da713beb9db98f0a82663b7e74855528d8894'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def digest(path):
    check(path.is_file() and path.resolve() == path, 'File')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    data = encode(obj) + b'\n'
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return hashlib.sha256(data).hexdigest()


def read(path, pin):
    check(path.is_file() and path.resolve() == path, 'Evidence')
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == pin, 'Changed evidence')
    return data


def layout(root, run):
    code = root / 'code'
    accept = run.startswith(('tx', 'ty'))
    folders = [(code / run, ACCEPT if accept else DENSE), (code / 'f3001', CENSUS)]
    if accept:
        folders.append((code / 'tf3001', LEXICAL))
    else:
        folders.append((root.parent / 'L2/code/d8803', REFERENCE))
    for folder, expected in folders:
        check(folder.is_dir() and folder.resolve() == folder, 'Package directory')
        files = {p.name: digest(p) for p in folder.iterdir()}
        check(hashlib.sha256(encode(files)).hexdigest() == expected, 'Package')
    pkg = root.parent / 'L1/text-v1/pkg'
    check(pkg.is_dir() and pkg.resolve() == pkg, 'Dedicated runtime')
    return [str(p) for p, _ in folders] + [str(pkg)]


def arguments(run, args):
    check(re.fullmatch('t[xy]36[0-9]{2}|t[gh]35[0-9]{2}', run), 'Run')
    stage = run[:2]
    size, pos, previous = {'tx': (2, -1, ''), 'ty': (7, 2, 'tx36'),
                           'tg': (6, 0, 'ty36'), 'th': (5, 0, 'tg35')}[stage]
    check(len(args) == size, 'Approval count')
    for i, value in enumerate(args):
        pattern = previous + '[0-9]{2}' if i == pos else '[a-f0-9]{64}'
        check(re.fullmatch(pattern, value), 'Approval format')


def waited(root, run, exit_pin, mark):
    logs = root / 'logs'
    end = json.loads(read(logs / (run + '.exit.json'), exit_pin))
    witness = dict(run=run, supervisor=end['supervisor'], returncode=0, exit_sha256=exit_pin)
    check(end['run'] == run and end['code'] == 0 and end['cause'] is None
          and read(logs / (run + '.wait.json'), mark) == encode(witness) + b'\n',
          'Wait evidence')
    return end


def admit(root, run, args):
    """Only use frozen validators, imported after their source checks."""
    logs = root / 'logs'
    if run.startswith('th'):
        import l3_dense_admit as dense

        name, receipt, exit_pin, wait, launch = args
        begun = json.loads(read(logs / (name + '.launch.json'), launch))
        check(begun['run'] == name and begun['package'] == DENSE, 'Mapping origin')
        arguments(name, begun['approvals'])
        waited(root, name, exit_pin, wait)
        doc = dense.terminal(root, name, DENSE, receipt, exit_pin)
        check(doc['inventory'] == [] and doc['peak_cuda'] == 0
              and digest(root / 'results' / name / 'mapping.npz') == doc['result']['file'],
              'Mapping')
        return args[:3]

    import l3_accept_verify as evidence

    if run.startswith('tg'):
        name, receipt, exit_pin, tx_wait, ty_wait, approved = args
        end = waited(root, name, exit_pin, ty_wait)
        pins = end['pins']
        evidence.inputs(name, pins)
        prior = waited(root, pins[2], pins[4], tx_wait)
        parent = json.loads(read(logs / 'te3301.exit.json', pins[1]))
        check(parent['end'] <= prior['start'] and prior['end'] <= end['start'], 'Overlap')
        report = evidence.verified(root, name, ACCEPT, pins, receipt, exit_pin)
        check(hashlib.sha256(encode(report)).hexdigest() == approved, 'Unapproved audit')
        return []

    pins = args[:6]
    evidence.available(root, run, pins)
    evidence.parents(root, pins)
    if run.startswith('ty'):
        waited(root, pins[2], pins[4], args[6])
        evidence.bridge(root, ACCEPT, pins)
    return pins


@contextmanager
def review(root):
    paths = root.parent / 'L2/gpu0.lock', root / 'supply.lock'
    with paths[0].open('rb') as first, paths[1].open('rb') as second:
        for path, f in zip(paths, (first, second), strict=True):
            check(path.resolve() == path and os.path.samestat(path.stat(), os.fstat(f.fileno())),
                  'Lock identity')
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def observe(root, run, proc):
    code = proc.wait()
    logs = root / 'logs'
    path = logs / (run + '.exit.json')
    pin = digest(path) if path.is_file() and path.resolve() == path else None
    row = dict(run=run, supervisor=proc.pid, returncode=code, exit_sha256=pin)
    mark = save(logs / (run + '.wait.json'), row)
    check(code == 0 and pin is not None, 'Supervisor did not finish')
    waited(root, run, pin, mark)
    return dict(row, wait_sha256=mark)


def idle():
    def query(field):
        cmd = ['nvidia-smi', '-i', '0', '--query-' + field, '--format=csv,noheader,nounits']
        return subprocess.check_output(cmd, text=True, timeout=8).strip()

    used, load, free = map(int, query('gpu=memory.used,utilization.gpu,memory.free').split(','))
    check(used < 256 and load < 6 and free > 21504 and not query('compute-apps=pid'),
          'GPU busy')


def environment(paths):
    return dict(HOME=str(Path.home()), PATH='/usr/bin:/bin', PYTHONNOUSERSITE='1',
                PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                VECLIB_MAXIMUM_THREADS='1', BLIS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', CUDA_VISIBLE_DEVICES='-1',
                TOKENIZERS_PARALLELISM='false')


def launch(root, run, core, args):
    arguments(run, args)
    check(type(core) is int and core in os.sched_getaffinity(0), 'CPU')
    logs = root / 'logs'
    check(all(p.is_dir() and p.resolve() == p for p in (
        root, logs, root / 'tmp', root / 'results')), 'Workspace')
    accept = run.startswith(('tx', 'ty'))
    pin, script = (ACCEPT, 'l3_accept_job.py') if accept else (DENSE, 'l3_dense_job.py')
    python = root.parent / 'L1/L1-venv/bin/python'
    with review(root):
        for key in ('supply', 'L3', 'te3301', 'td3301', run):
            check(not os.path.lexists(logs / (key + '.stop')), 'Stop')
        paths = layout(root, run)
        validators = layout(root, args[0]) if run.startswith('tg') else paths
        original = sys.path[:]
        try:
            sys.path[:0] = validators
            tail = admit(root, run, args)
        finally:
            sys.path[:] = original
        if run.startswith('th'):
            idle()
        reserved = [logs / (run + ext) for ext in ('.exit.json', '.wait.json', '.log')]
        reserved.extend([root / 'results' / run, root / 'tmp' / run])
        check(not any(os.path.lexists(p) for p in reserved), 'Prior attempt')
        claim = dict(run=run, cpu=core, package=pin, approvals=args, owner=os.getpid(),
                     helper=digest(Path(__file__).resolve()))
        mark = save(logs / (run + '.launch.json'), claim)

    # The supervisor must take both locks itself, not inherit review descriptors.
    cmd = [str(python), '-B', '-s', '-P', '-u', str(root / 'code' / run / script),
           'start', run, pin, str(core), *tail]
    proc = subprocess.Popen(cmd, cwd=root, env=environment(paths), stdin=subprocess.DEVNULL)
    return dict(observe(root, run, proc), launch_sha256=mark)


if __name__ == '__main__':
    os.umask(0o077)
    base = Path.home() / 'Working/LibEvoke/L3'
    fingerprint, name, cpu, *proof = sys.argv[1:]
    check(sys.flags.isolated and sys.dont_write_bytecode
          and Path(sys.executable) == base.parent / 'L1/L1-venv/bin/python'
          and digest(Path(__file__)) == fingerprint, 'Isolated parent')
    clean = environment([])
    os.environ.clear()
    os.environ.update(clean)
    print(encode(launch(base, name, int(cpu), proof)).decode(), flush=True)
