"""Single-use Rio successor. Requires an independently reviewed plan."""

import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from l3_dense_admit import sources
from l3_dense_job import L1, LOCKS, offline, peak_kib, retained
from l3_dense_pilot import sync_dir
from l3_supply_run import encode, save
from l3_train_guard import GIB, HERE, ROOT, check, digest, environment, gpu
from l3_wemm_first import LIMIT
from l3_wemm_job import available, idle
from l3_wemm_successor import plan, produce, reopen


def health(doc, locks):
    retained(locks)
    stop = ROOT / 'logs' / (doc['prior'][0] + '.stop')
    check(not os.path.lexists(stop), 'First stopped')
    return available(doc)


def live(doc, locks, owner, deadline):
    free, memory = health(doc, locks)
    check(os.getppid() == owner and time.monotonic() < deadline, 'Supervision')
    return free, memory


def load_checked(doc, guard):
    from l3_dense_teacher import load

    idle()
    check(guard() >= doc['budget']['floor'], 'Preload floor')
    teacher = load(L1 / 'text-v1/models/9B')
    check(guard() >= doc['budget']['floor'], 'Loaded payload floor')
    return teacher


def worker(doc, pin, owner, locks):
    started, tick = time.time(), time.monotonic()
    deadline = float(os.environ['WEMM_SUPERVISOR_DEADLINE'])
    check(tick < deadline <= tick + LIMIT, 'Worker deadline')
    run = doc['run']
    check(os.getppid() == owner and os.sched_getaffinity(0) == {doc['cpu']}
          and os.nice(0) >= 15 and resource.getrlimit(resource.RLIMIT_CPU)[0] == LIMIT
          and os.environ['CUDA_VISIBLE_DEVICES'] == '0'
          and os.environ['HF_HUB_OFFLINE'] == '1', 'Worker environment')
    space, ram = health(doc, locks)
    check(ram >= 32 * GIB and space >= doc['budget']['floor'], 'Initial resources')
    stats = dict(initial_disk=space, initial_ram=ram, min_disk=space, min_ram=ram, samples=0)

    def guard():
        free, memory = live(doc, locks, owner, deadline)
        stats['min_disk'] = min(stats['min_disk'], free)
        stats['min_ram'] = min(stats['min_ram'], memory)
        stats['samples'] += 1
        check(peak_kib(resource.getrusage(resource.RUSAGE_SELF)) < 32 * 2 ** 20, 'RSS')
        torch = sys.modules.get('torch')
        if torch and torch.cuda.is_initialized():
            cuda = torch.cuda
            unused, total = cuda.mem_get_info()
            stats.update(free_cuda=min(stats.get('free_cuda', total), unused), total_cuda=total,
                         peak_cuda=cuda.max_memory_allocated(), reserved=cuda.max_memory_reserved())
            check(0 < unused and stats['peak_cuda'] <= 22 * GIB, 'CUDA budget')

        return free

    def loader():
        return load_checked(doc, guard)

    guard()
    offline()
    out = ROOT / 'results' / run
    out.mkdir()
    sync_dir(out.parent)
    try:
        lock = dict(run=run, plan=pin, pid=os.getpid(), supervisor=owner, start=started)
        save(out / 'lock.json', lock)
        sync_dir(out)
        before = time.monotonic()
        ref, part, _ = reopen(ROOT, doc, guard)
        admit_s = time.monotonic() - before
        check(health(doc, locks)[0] >= doc['budget']['floor'], 'Remaining payload')
        check(plan(ROOT, run, pin) == doc, 'Parent drift')
        output, load_s = produce(ROOT, doc, pin, ref, part, loader, guard)
        sources(ROOT)
        check(plan(ROOT, run, pin) == doc, 'Plan drift')
        guard()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        elapsed = time.monotonic() - tick
        cpu_s = usage.ru_utime + usage.ru_stime
        check(0 < elapsed < LIMIT and 0 < cpu_s < LIMIT
              and stats.get('peak_cuda', 0) > 0, 'Worker usage')
        result = dict(lock, **stats, output=output, cpu_s=cpu_s, load_s=load_s,
                      admit_s=admit_s, elapsed=elapsed, peak_kib=peak_kib(usage))
        receipt = save(out / 'receipt.json', result)
        save(out / 'done.json', dict(sha256=receipt))
        sync_dir(out)
        print('Done', run, receipt, flush=True)
    except BaseException as exc:
        save(out / 'failure.json', dict(error=type(exc).__name__, time=time.time()))
        sync_dir(out)
        raise


def monitor(proc, doc, pin, locks, start):
    while proc.poll() is None:
        try:
            remaining = LIMIT - (time.monotonic() - start)
            check(remaining > 0, 'Deadline')
            proc.wait(timeout=min(remaining, 5))
        except subprocess.TimeoutExpired:
            health(doc, locks)
            check(time.monotonic() - start < LIMIT, 'Deadline')
            check(not set(gpu('compute-apps=pid').split()) - {str(proc.pid)}, 'Contention')
            try:
                status = Path(f'/proc/{proc.pid}/status').read_text()
            except FileNotFoundError:
                continue
            if 'VmHWM:' in status:
                check(int(status.split('VmHWM:')[1].split()[0]) < 32 * 2 ** 20, 'RSS')
    health(doc, locks)
    check(not set(gpu('compute-apps=pid').split()) - {str(proc.pid)}, 'Final contention')
    sources(ROOT)
    check(plan(ROOT, doc['run'], pin) == doc and time.monotonic() - start < LIMIT, 'Final')


def supervise(doc, pin, locks):
    run, cpu = doc['run'], doc['cpu']
    sources(ROOT)
    space, ram = health(doc, locks)
    check(cpu in os.sched_getaffinity(0) and ram >= 32 * GIB
          and space >= doc['budget']['floor'], 'CPU/RAM/payload')
    idle()
    offline()
    log = ROOT / 'logs' / (run + '.log')
    final = log.with_suffix('.exit.json')
    check(not any(os.path.lexists(p) for p in (ROOT / 'results' / run, ROOT / 'tmp' / run,
              final, log, log.with_suffix('.wait.json'))), 'Prior run')
    env = environment(run)
    paths = [HERE, ROOT / 'code/f3001', ROOT.parent / 'L2/code/d8803', L1 / 'text-v1/pkg']
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), HF_MODULES_CACHE=env['TMPDIR'])
    cmd = [str(L1 / 'L1-venv/bin/python'), '-B', '-u', str(Path(__file__).resolve()),
           'work', run, pin, str(os.getpid()), *map(str, locks)]

    def setup():
        os.nice(15)
        os.sched_setaffinity(0, {cpu})
        resource.setrlimit(resource.RLIMIT_CPU, (LIMIT, LIMIT + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    status = dict(run=run, plan=pin, supervisor=os.getpid(), start=time.time())
    start = time.monotonic()
    env['WEMM_SUPERVISOR_DEADLINE'] = repr(start + LIMIT)
    with log.open('xb') as stream:
        stream.write(encode(status) + b'\n')
        stream.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, preexec_fn=setup,
                                pass_fds=locks, stdout=stream, stderr=subprocess.STDOUT)
        status.update(cause=None, pid=proc.pid)
        try:
            monitor(proc, doc, pin, locks, start)
        except BaseException as exc:
            status['cause'] = type(exc).__name__
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            stream.write(f'Exit {proc.returncode}\n'.encode())
            stream.flush()
            os.fsync(stream.fileno())
    status.update(code=proc.returncode, log_sha256=digest(log), end=time.time())
    save(final, status)
    sync_dir(log.parent)
    check(status['code'] == 0 and status['cause'] is None, 'Failed successor')


if __name__ == '__main__':
    os.umask(0o077)
    mode, run_id, fingerprint, *tail = sys.argv[1:]
    check(HERE == ROOT / 'code' / run_id, 'Package location')
    if mode == 'start' and not tail:
        with LOCKS[0].open('rb') as a, LOCKS[1].open('rb') as b:
            descriptors = a.fileno(), b.fileno()
            retained(descriptors)
            supervise(plan(ROOT, run_id, fingerprint), fingerprint, descriptors)
    else:
        check(mode == 'work' and len(tail) == 3, 'Arguments')
        worker(plan(ROOT, run_id, fingerprint), fingerprint, int(tail[0]), tuple(map(int, tail[1:])))
