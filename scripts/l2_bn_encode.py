"""Use the same compact mSlideOn pass on a different locked TRAIN source."""

import json
from pathlib import Path

from l1_encode import check, digest
import l2_bn_supply as supply
from l2_fiqa_run import parent, run
import l2_sw_encode as encoder
import l2_sw_supply as isolation

SOURCE = '3cf66887a072be6a926a59173770d7b270689f87abd1724dcdfde713cfcbc089'


def prepare():
    root, result = parent('j6611', SOURCE)
    check(result['summary']['ready'] and result['stage'] == 'L2.66a-article-supervision', 'No clearance')
    for module in (supply, isolation):
        path = Path(module.__file__)
        check(digest(path) == result['code'][path.name], 'Code drift')
    topics, docs, labels = supply.load(root)
    roles = json.loads((root / 'roles.json').read_text())
    check(roles == isolation.split(topics, docs, labels), 'Roles')
    for k, v in supply.audit(topics, labels, roles).items():
        check(v == result[k], 'Supply drift')
    return SOURCE, topics, docs, roles


def experiment(out):
    return encoder.experiment(out, inputs=prepare)


if __name__ == '__main__':
    run('L2.66b-bengali-encoding', experiment, gpu=True)
