"""Count available general supervision without fitting or scoring."""

import argparse
import json
from pathlib import Path

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l1132_anchorbank import roster
from l1134_supervision import budget, judgments, supply

PARENT = 'c9fa8d61a6a9ee90a18930f3319d55b40358a49931404f2b18d91b0f209fa49b'
FROZEN = '31fd1c716bc76f5acd607604206c5bef13ea8786597ea8e24c1c0e591079663e'
SUPPLY = '32b81cafdb2f553f0f521c5766ebb8ba2be615128d30ec4ad959c3dfe347806d'


def config():
    files = ['l1-134-supervision.md', 'l1134_supervision.py', 'l1134_run.py', 'test_l1134.py']
    check(digest(Path('../supply-v1133/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../banks-v1131/results/fit.json')) == SUPPLY, 'Inventory')
    path = Path('../anchorbank-v1132/results/fit.json')
    check(digest(path) == FROZEN, 'Identity')
    check(json.loads(path.read_text())['config']['parent'] == SUPPLY, 'Roster mismatch')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, inventory=SUPPLY, frozen=FROZEN)


def run(small):
    info = []
    for i, bank in enumerate(roster()):
        y = judgments(bank[:32] if small else bank)
        if not small:
            check(supply(y[:32]) == receipt('smoke')['scores']['banks'][i], 'Pilot mismatch')
        info.append(supply(y))
    return dict(banks=info, budget=budget(info))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    bind(dest, dict(config=setup, scores=scores))
    print(scores)


if __name__ == '__main__':
    main()
