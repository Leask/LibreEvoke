"""Read the reserved Bengali questions once after checking frozen artifacts."""

from l1_encode import check
import l2_bn_fit as bn
from l2_fiqa_run import run
from l2_sw_evaluate import experiment as readout


def experiment(out):
    result = readout(out, key='j6613', stage=bn.STAGE, source=bn.SOURCE, extra=(bn,))
    check(result['summary']['n'] == result['summary']['groups'] == 325, 'Readout identity')
    return result


if __name__ == '__main__':
    run('L2.66d-retrieval', experiment)
