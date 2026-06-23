# Q2 Stage-B B16 Judged Pair Audit

## Qrels Coverage

| dataset | judged pairs | positive | nonpositive | scores |
|---|---:|---:|---:|---|
| fiqa | 1706 | 1706 | 0 | [1.0] |
| nfcorpus | 12334 | 12334 | 0 | [1.0, 2.0] |
| scifact | 339 | 339 | 0 | [1.0] |

## Regression Pair Availability

### b5_step1500 vs b2_step6000

| dataset | regressions | blockers | unjudged blockers | judged nonrel blockers | safe pair queries | safe pairs |
|---|---:|---:|---:|---:|---:|---:|
| fiqa | 143 | 3842 | 3842 | 0 | 0 | 0 |
| nfcorpus | 79 | 1458 | 1458 | 0 | 0 | 0 |
| scifact | 68 | 1010 | 1010 | 0 | 0 | 0 |

### b5_step1500 vs b5_step2500

| dataset | regressions | blockers | unjudged blockers | judged nonrel blockers | safe pair queries | safe pairs |
|---|---:|---:|---:|---:|---:|---:|
| fiqa | 77 | 1829 | 1829 | 0 | 0 | 0 |
| nfcorpus | 48 | 1631 | 1631 | 0 | 0 | 0 |
| scifact | 49 | 1222 | 1222 | 0 | 0 | 0 |

## Decision

Current M311 FIQA/NFCorpus/SciFact roots do not contain explicit nonpositive qrels. Regression blockers are therefore unjudged, not safe judged negatives. Do not train repair pairs from these blockers without external adjudication or a different qrels source with explicit nonrelevant judgments.
