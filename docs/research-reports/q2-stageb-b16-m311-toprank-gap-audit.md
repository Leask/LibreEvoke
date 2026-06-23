# q2_stageb_b16_m311 Top-Rank Gap Audit

## Aggregate

### b5_step1500

| dataset | queries | hit20 | hit100 | mrr20 | missing |
|---|---:|---:|---:|---:|---:|
| fiqa | 648 | 0.450617 | 0.629630 | 0.098864 | 240 |
| nfcorpus | 323 | 0.653251 | 0.795666 | 0.181077 | 66 |
| scifact | 300 | 0.743333 | 0.876667 | 0.217183 | 37 |

### b2_step6000

| dataset | queries | hit20 | hit100 | mrr20 | missing |
|---|---:|---:|---:|---:|---:|
| fiqa | 648 | 0.447531 | 0.634259 | 0.096610 | 237 |
| nfcorpus | 323 | 0.665635 | 0.786378 | 0.183136 | 69 |
| scifact | 300 | 0.750000 | 0.873333 | 0.209910 | 38 |

### b5_step2500

| dataset | queries | hit20 | hit100 | mrr20 | missing |
|---|---:|---:|---:|---:|---:|
| fiqa | 648 | 0.453704 | 0.626543 | 0.099786 | 242 |
| nfcorpus | 323 | 0.653251 | 0.798762 | 0.176720 | 65 |
| scifact | 300 | 0.746667 | 0.876667 | 0.215482 | 37 |

## Comparisons

### b5_step1500 vs b2_step6000

| dataset | main better | compare better | tied | compare top20 -> main miss20 | compare top100 -> main miss100 |
|---|---:|---:|---:|---:|---:|
| fiqa | 169 | 143 | 336 | 9 | 3 |
| nfcorpus | 96 | 79 | 148 | 6 | 1 |
| scifact | 105 | 68 | 127 | 2 | 0 |

#### Largest Regressions: fiqa

| query_id | main rank | compare rank | query |
|---|---:|---:|---|
| beir15:fiqa:q:3735 | None | 91 | Shorting Stocks And Margin Account Minimum |
| beir15:fiqa:q:7145 | None | 93 | Are there “buy and hold” passively managed funds? |
| beir15:fiqa:q:7178 | None | 95 | Should an ADR that is being delisted be sold off? |
| beir15:fiqa:q:8275 | 62 | 31 | Buy/Selling prices at the stock exchange represent someone Selling/Buying at that price? |
| beir15:fiqa:q:7096 | 98 | 77 | What's the formula for profits and losses when I delta hedge? |

#### Largest Regressions: nfcorpus

| query_id | main rank | compare rank | query |
|---|---:|---:|---|
| beir15:nfcorpus:q:PLAIN-2760 | None | 43 | Eating Healthy on a Budget |
| beir15:nfcorpus:q:PLAIN-2590 | 23 | 4 | Do Vegetarians Get Enough Protein? |
| beir15:nfcorpus:q:PLAIN-468 | 19 | 2 | Is vitamin D3 (cholecalciferol) preferable to D2 (ergocalciferol)? |
| beir15:nfcorpus:q:PLAIN-2660 | 27 | 11 | How Long to Detox From Fish Before Pregnancy? |
| beir15:nfcorpus:q:PLAIN-1374 | 25 | 11 | hormonal dysfunction |

#### Largest Regressions: scifact

| query_id | main rank | compare rank | query |
|---|---:|---:|---|
| beir15:scifact:q:1179 | 77 | 56 | The PRR MDA5 has a central DExD/H RNA helices domain. |
| beir15:scifact:q:544 | 81 | 63 | IFIT1 restricts viral replication by sequestrating mis-capped viral RNAs. |
| beir15:scifact:q:300 | 39 | 22 | Cytosolic proteins bind to iron-responsive elements on mRNAs coding for DMT1. Cytosolic proteins bind to iron-responsive elements on mRNAs coding for proteins i |
| beir15:scifact:q:729 | 25 | 12 | Lymphadenopathy is observed in knockin mouse lacking the SHP-2 MAPK pathway. |
| beir15:scifact:q:1363 | 11 | 2 | Venules have a thinner or absent smooth layer compared to arterioles. |

### b5_step1500 vs b5_step2500

| dataset | main better | compare better | tied | compare top20 -> main miss20 | compare top100 -> main miss100 |
|---|---:|---:|---:|---:|---:|
| fiqa | 79 | 77 | 492 | 2 | 0 |
| nfcorpus | 42 | 48 | 233 | 0 | 2 |
| scifact | 30 | 49 | 221 | 1 | 0 |

#### Largest Regressions: fiqa

| query_id | main rank | compare rank | query |
|---|---:|---:|---|
| beir15:fiqa:q:9115 | 18 | 10 | Why does the calculation for percentage profit vary based on whether a position is short vs. long? |
| beir15:fiqa:q:9391 | 63 | 58 | Should I replace bonds in a passive investment strategy |
| beir15:fiqa:q:7344 | 6 | 2 | How is the Dow divisor calculated? |
| beir15:fiqa:q:7992 | 10 | 6 | What type of pension should I get? |
| beir15:fiqa:q:852 | 5 | 2 | Dalbar: How can the average investor lose money? |

#### Largest Regressions: nfcorpus

| query_id | main rank | compare rank | query |
|---|---:|---:|---|
| beir15:nfcorpus:q:PLAIN-2760 | None | 45 | Eating Healthy on a Budget |
| beir15:nfcorpus:q:PLAIN-987 | None | 100 | cumin |
| beir15:nfcorpus:q:PLAIN-3171 | 60 | 31 | Convergence of Evidence |
| beir15:nfcorpus:q:PLAIN-3372 | 90 | 81 | The Healthiest Sweetener |
| beir15:nfcorpus:q:PLAIN-2261 | 18 | 10 | trans fats |

#### Largest Regressions: scifact

| query_id | main rank | compare rank | query |
|---|---:|---:|---|
| beir15:scifact:q:275 | 7 | 2 | Combining phosphatidylinositide 3-kinase and MEK 1/2 inhibitors is effective at treating KRAS mutant tumors. |
| beir15:scifact:q:859 | 10 | 5 | Normal expression of RUNX1 has tumor-promoting effects. |
| beir15:scifact:q:300 | 39 | 34 | Cytosolic proteins bind to iron-responsive elements on mRNAs coding for DMT1. Cytosolic proteins bind to iron-responsive elements on mRNAs coding for proteins i |
| beir15:scifact:q:384 | 91 | 86 | Epidemiological disease burden from noncommunicable diseases is more prevalent in low economic settings. |
| beir15:scifact:q:985 | 5 | 2 | Pseudogene PTENP1 regulates the expression of PTEN by functioning as an miRNA decoy. |
