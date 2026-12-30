"""Read-only d8803/d8804 exit audit on Rio, not a launcher or scorer.

Use under a CPU-only supervisor. Verify the two log pins manually first.
A late observation may fail to prove the elapsed bound. That does not
establish an overrun and is never a reason to start the encoder again.
"""

import ast
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import re
import subprocess
import time

from l3_reference_slots import (
    CAPTURE_LOCK, FRESH, INVENTORY, digest, names, receipt, regular, require, windows,
)


BOOT = 'c67ecdf9-32cc-42fc-afd6-05ff63cf2d10'
PANES = {'d8803': ('%1', 12006, 64563), 'd8804': ('%3', 14943, 88092)}
PACKAGES = {
    'd8803': '563a539dbcf20e2642b1932e0e4da713beb9db98f0a82663b7e74855528d8894',
    'd8804': '034ba6bdbbb45cdb5154209ad3ea4737e068eb686793a58c0d0c6248814e8a7c',
}
FORMAT = ('#{pid}|#{session_name}|#{pane_id}|#{pane_pid}|#{pane_dead}|'
          '#{pane_dead_status}|#{pane_dead_signal}|#{pane_dead_time}')
PRIOR = 9900
LIMIT = 64800
BOUNDARY = 68608
PEAK = 19743684096
OLD_LOG = 'baf5fb887ab1670dc9e717b116d5bf311f23002f160c4536320900acb3d69ecd'
SCORE_FILES = {'calibration.json', 'cosines.npy', 'retrieval.npz'}


def exit_time(run, line, now):
    pane, pid, _ = PANES[run]
    fields = line.rstrip('\n').split('|')
    require(fields[:-1] == ['12004', 'evoke-l2-' + run, pane, str(pid), '1', '0', '']
            and fields[-1].isdigit(), 'Missing or unsuccessful exit: ' + run)
    stamp = int(fields[-1])
    # Both pidfds were still live on this boot at this UTC second.
    require(1798521103 <= stamp <= now, 'Invalid exit time')
    return stamp


def terminal(root):
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT
            and os.sysconf('SC_CLK_TCK') == 100, 'Different boot or tick rate')
    require(not any(os.path.lexists(root / 'logs' / (p + '.stop'))
                    for p in ('d8802', *PANES)), 'Operator stop')
    ends = {}
    for run, (pane, pid, _) in PANES.items():
        line = subprocess.check_output(
            ['tmux', 'display-message', '-p', '-t', pane, FORMAT], text=True, timeout=4)
        ends[run] = exit_time(run, line, time.time())
        require(not os.path.lexists('/proc/' + str(pid)), 'Live or reused PID')
    require(ends['d8803'] <= ends['d8804'], 'Exit order')
    return ends


def elapsed(now_ns, recorded):
    # Read after both exits. Round the launch tick down by another tick
    # and the observation up to a second. Includes post-exit idle time.
    start = (PANES['d8803'][2] - 1) * 10_000_000
    upper = PRIOR + (now_ns - start + 999_999_999) // 1_000_000_000
    require(0 < recorded and PRIOR + recorded <= upper, 'Inconsistent process time')
    require(upper < LIMIT, 'Observation cannot certify the 18-hour bound')
    return upper


def trace(lines, pin, summary):
    stamps = [line for line in lines if re.match(r'^[0-9a-f]{64} ', line)]
    require(len(stamps) == 1 and stamps[0].startswith(pin + ' ')
            and stamps[0] == lines[-1] and ast.literal_eval(stamps[0][65:]) == summary,
            'Ambiguous log receipt')


def budgets(old, current, rec):
    earlier = [32, 256, 4096, *range(8192, BOUNDARY, 8192)]
    resumed = [BOUNDARY + 512, BOUNDARY + 4096, *range(9 * 8192, FRESH, 8192), FRESH]
    marks = rec['timings']
    require(set(marks) == {str(i) for i in earlier + resumed}, 'Timing coverage')
    t = 0.
    peak = 0
    for log, points in ((old, earlier), (current, resumed)):
        events = [s for s in log if s.startswith('Budget verified')]
        for line, point in zip(events, points, strict=True):
            prefix = 'Budget verified ' + str(point) + ' seconds '
            value = marks[str(point)]
            require(math.isfinite(value) and t < value < LIMIT, 'Invalid time')
            measured = int(line.split()[-1])
            require(line == f'{prefix}{round(value, 2)} peak {measured}', 'Budget drift')
            require(0 < measured <= 22 * 2 ** 30 and measured >= peak, 'Peak allocation')
            t, peak = value, measured
        if points is earlier:
            require(t < PRIOR and peak == PEAK, 'Prior observations')
            t = PRIOR
    recovery = rec['recovery']
    require(recovery['prior_seconds_upper'] == PRIOR and recovery['prior_logged_peak'] == PEAK
            and t < recovery['cumulative_seconds_upper'] <= PRIOR + rec['seconds'] < LIMIT
            and 0 < recovery['resumed_peak'] <= peak
            and peak == max(PEAK, recovery['resumed_peak']) == rec['summary']['peak'],
            'Cumulative bounds')
    return len(earlier + resumed)


def reviewed(root, run, pin, expected):
    folder = root / 'results' / run
    doc = receipt(folder, pin, expected)
    lock = json.loads((folder / 'lock.json').read_bytes())
    hashes = {p.name: digest(p) for p in (root / 'code' / run).iterdir()}
    raw = json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()
    require(hashlib.sha256(raw).hexdigest() == PACKAGES[run] and hashes == lock['code']
            and doc['inventory'] == INVENTORY and doc['seconds'] > 0
            and all(doc[k] == v for k, v in lock.items()), 'Job identity')
    log = regular(root / 'logs' / (run + '.log')).read_bytes()
    lines = log.decode().splitlines()
    trace(lines, pin, doc['summary'])
    for name in sorted(expected):
        require(digest(folder / name) == doc['files'][name], 'Payload drift: ' + name)
    require(digest(folder / 'receipt.json') == pin, 'Receipt changed')
    return doc, lines, hashlib.sha256(log).hexdigest()


def lineage(root, capture, score):
    folder = root / 'results/d8803'
    expected = names('document', FRESH, 6) | {'mapping.npz'}
    c, log, h1 = reviewed(root, 'd8803', capture, expected)
    s, report, h2 = reviewed(root, 'd8804', score, SCORE_FILES)
    require(c['lock'] == CAPTURE_LOCK and c['stage'] == 'L2.88b-WeMM-reference'
            and s['stage'] == 'L2.88c-full-reference' and s['parent'] == capture
            and c['code'].items() <= s['code'].items() and c['deps'] == s['deps']
            and report.count('Parent verified ' + capture) == 1, 'Wrong lineage')
    old = regular(root / 'logs/d8801.log').read_bytes()
    require(hashlib.sha256(old).hexdigest() == c['recovery']['log'] == OLD_LOG,
            'Prior budget log')
    count = budgets(old.decode().splitlines(), log, c)
    chain = hashlib.sha256()
    for a, b in windows(FRESH):
        chain.update((folder / f'document-{a:06d}.json').read_bytes())
        if b == BOUNDARY:
            require(chain.hexdigest() == c['recovery']['sha'] ==
                    '50c1f279c4dbb3ab9ab144ad7597346f8a0542d48a8ba8b304432c56d2823bca',
                    'Lost pre-restart prefix')
        if b == 204800:
            require(chain.hexdigest() ==
                    '9a36e026b2aaf69083d9b681733684d6fa230e90e86105b3db4cf442551f9e65',
                    'Lost observed prefix')
    return dict(capture=capture, score=score, capture_log=h1, score_log=h2,
                chain=chain.hexdigest(), checkpoints=count,
                capture_seconds=c['seconds'], score_seconds=s['seconds'],
                cumulative_seconds=c['recovery']['cumulative_seconds_upper'],
                observed_peak=c['summary']['peak'])


def verify(root, capture, score):
    """Require both terminal processes before touching any result artifacts."""
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1'
            and len(os.sched_getaffinity(0)) == 1, 'CPU only')
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    require(root == home / 'Working/LibEvoke/L2' and root.resolve() == root
            and all(re.fullmatch('[0-9a-f]{64}', p) for p in (capture, score)), 'Inputs')
    ends = terminal(root)
    seen = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    waiter = regular(root / 'code/d8804/l2_reference_wait.py')
    with waiter.open('rb') as owner, regular(root / 'gpu0.lock').open('rb') as lock:
        for f in (owner, lock):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = lineage(root, capture, score)
        bound = elapsed(seen, info['capture_seconds'])
        require(terminal(root) == ends, 'Terminal evidence changed')
        return dict(info, boot=BOOT, exits=ends, observed_boottime_ns=seen,
                    cumulative_process_upper=bound)
