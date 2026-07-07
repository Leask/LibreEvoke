# M697 Atom Quota Expansion Audit

M697 tests whether the M696 atom-level truncation diagnosis is actionable by increasing source-specific atom candidate budgets.

## Aggregate Coverage

| Mode | Rows | Atom visibility | Any-hit rows | Full-hit rows | Visible atoms | Target atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `support_atoms48` | 29 | 0.263393 | 29 | 0 | 118 | 448 |
| `support_atoms96` | 29 | 0.381696 | 29 | 3 | 171 | 448 |
| `support_atoms192` | 29 | 0.627232 | 29 | 11 | 281 | 448 |
| `support_atoms384` | 29 | 0.883929 | 29 | 16 | 396 | 448 |
| `support_only384` | 29 | 0.883929 | 29 | 16 | 396 | 448 |
| `composite_atoms192` | 29 | 0.631696 | 29 | 11 | 283 | 448 |
| `oracle_teacher48` | 29 | 0.937500 | 29 | 22 | 420 | 448 |

## Interpretation

M697 finds that source-specific atom quota expansion is viable: support_atoms384 lifts target visibility from 0.263393 to 0.883929. Train the next compiler with this expanded atom candidate interface.

## Decision

Proceed to a source-aware compiler using expanded qrels-free atom candidate budgets, then evaluate through native shared15.
