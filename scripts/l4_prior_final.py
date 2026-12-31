"""Read the locked L4.19 systems on the new TRAIN panel exactly once."""

from dataclasses import dataclass
from pathlib import Path
import sys

from l4_ladder import load
from l4_prior_audit import audit, decision
from l4_repair import verified
from l4_run import check, save


@dataclass(frozen=True)
class SinglePanel:
    """One file stem for the audit, one label for the fold batch reader."""

    name: str

    def __str__(self):
        return self.name

    def __iter__(self):
        return iter((self.name,))


def sources(name, pin):
    fresh, info = verified(name, pin)
    _, previous = verified(*info['source'])
    fit, frozen = verified(*previous['source'])
    _, labels = verified(*frozen['source'])
    bank, meta = verified(*labels['source'])
    check(frozen['ready'] and previous['ready'], 'Not locked')
    return fresh, fit, bank, meta['unit']


def main(out, name, pin):
    fresh, fit, bank, unit = sources(name, pin)
    table = load(bank, 'docs')
    report, _ = audit(out, SinglePanel('next'), fresh, table, unit, fit)
    check(report['families'] == 32, 'Incorrect test denominator')
    save(out / 'summary.json', dict(source=[name, pin], result=report,
                                    decision=decision(report)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
