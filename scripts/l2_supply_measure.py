"""After L2.37a identity lock only: check strict preference supply."""

import json

from l1_encode import check
from l2_supply_grades import labels, summary
from l2_supply_run import ROOT, load, raw, run, save

PARENT = 'b68789131f8d9530bc7e656165e8b85514be70e80aa2bcbd087dffc19e52fc97'


def measure(out):
    parent = ROOT / 'results' / 'i3701'
    check(not (parent / 'failure.json').exists(), 'Parent failure')
    check((parent / 'done.json').is_file(), 'Parent incomplete')
    check(json.loads((parent / 'done.json').read_text())['receipt'] == PARENT, 'Receipt')
    receipt = load(parent / 'receipt.json', PARENT)
    check(receipt['stage'] == 'L2.37a' and receipt['summary']['eligible_for_grades'], 'Gate')
    rows = load(parent / 'identities.json', receipt['roster'])
    pilot = load(parent / 'pilot.json', receipt['pilot'])
    check(len(rows) == receipt['summary']['lists'] >= 4096, 'Count')
    check(pilot == rows[:32] and len(pilot) == 32, 'Ordered pilot')
    path = raw('examples')
    first = labels(path, pilot)
    pilot_hash = save(out / 'pilot.json', first)
    all_grades = labels(path, rows)
    check(all_grades[:32] == load(out / 'pilot.json', pilot_hash), 'Label replay')
    grades = save(out / 'grades.json', all_grades)
    counts = summary(rows, load(out / 'grades.json', grades))
    check(sum(map(len, all_grades)) == receipt['summary']['pairs'], 'Pair count')
    return dict(parent=PARENT, roster=receipt['roster'], grades=grades,
                pilot=pilot_hash, summary=counts)


if __name__ == '__main__':
    run('L2.37b', measure)
