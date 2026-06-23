# ii42 M320 Dense-Assisted Posting-Native Atom Encoder Plan

## Summary

M320 tests a stricter version of the current BM25+SAE direction:

```text
text -> encoder -> final posting atoms -> BM25 + latent unified retrieval
```

Dense retrieval is still used as a teacher, but no longer as the primary
representation target. The primary target is final retrieval behavior inside a
posting engine: qrel positives should be admitted and ranked, BM25 false
positives should be suppressed by semantic atoms, and the produced atoms must
have usable df/fanout.

This is different from the older SAE-first route:

```text
text -> dense-like SAE representation -> latent atoms -> post-hoc fusion
```

M320 keeps dense semantic supervision as an auxiliary stabilizer, while making
the exported posting atoms the training object.

## Hypothesis

The current M310 results show that candidate coverage is no longer the main
blocker. The harder problem is top-rank admission/scoring after BM25 and latent
terms meet. A posting-native encoder may improve this because the model learns
which atoms are useful as inverted-index terms, instead of first learning an
SAE reconstruction space and later trying to make that space behave like
postings.

Dense teacher is still important. Without it, direct posting objectives can
overfit local qrels and produce unstable heldout behavior. Therefore M320
should be:

- retrieval-native in the main loss;
- dense-assisted in auxiliary supervision;
- BM25-aware in hard negatives and false-positive suppression;
- fanout-aware before export, not only after export.

## Training Objective

For each training triple `(query, positive_doc, negative_doc)`:

- `negative_doc` is primarily a BM25 hard negative.
- Dense teacher score is computed from the same frozen embedding backbone.
- The encoder outputs query/doc atom vectors.
- Atom vectors are scored through a differentiable BM25-like posting score.

The loss has five parts:

1. **Posting rank loss**
   - Positive atom-BM25 score should beat BM25 hard negatives.
   - This is the main objective.

2. **Dense teacher retention**
   - If dense teacher clearly prefers the qrel positive over the hard negative,
     the atom posting score should preserve that ordering.
   - This protects semantic generalization without forcing atoms to mimic
     dense vectors directly.

3. **Positive atom coverage**
   - Query atoms should overlap with positive document atoms under atom IDF.
   - This avoids learning a scorer that only works through accidental logits.

4. **BM25 false-positive suppression**
   - Query atoms should not broadly overlap with BM25 hard negatives when dense
     and qrels disagree with BM25.
   - This makes latent atoms complement lexical BM25 instead of duplicating it.

5. **Fanout and background overlap penalties**
   - Head atoms and broad background overlap are penalized.
   - The goal is a posting vocabulary that can be stored and queried cheaply.

## M320.0 Canary Scope

The first version is intentionally small and comparable with prior direct
posting work:

- reuse M1050 multi-dataset preparation;
- reuse M1040 atom-BM25 and unified lexical+atom evaluation;
- add dense-assisted retrieval-native loss;
- run on small BEIR datasets first, then expand only if heldout metrics and
  df/fanout move in the right direction.

The first canary should compare:

- lexical BM25;
- posting-native atom-BM25;
- lexical BM25 + posting-native atoms;
- M1040/M1050 direct-posting baselines where available.

## Promotion Gate

M320 should only continue if it improves at least one of these without a
serious regression:

- heldout atom-BM25 ranking quality over M1040/M1050-style direct posting;
- unified BM25+atom ranking over M310 fixed policies on the same small surface;
- df/fanout compared with M310/M1050;
- query-time posting reads or touched docs at comparable quality.

If atom-only heldout collapses or fanout explodes, stop and redesign the
objective before scaling.

## Non-Goals

- Do not remove dense teacher from training.
- Do not claim dense-free product readiness.
- Do not freeze SQL/API.
- Do not merge this into the M310 evaluator until the canary shows signal.

## First Implementation

Files:

- `scripts/research_sae_m320_dense_assisted_posting_atoms.py`

Expected first run shape:

```bash
python3 scripts/research_sae_m320_dense_assisted_posting_atoms.py \
  --datasets-root /path/to/beir/root \
  --dataset nfcorpus \
  --dataset scifact \
  --output-json /tmp/m320.json \
  --checkpoint-path /tmp/m320.pt \
  --device cuda \
  --rank-epochs 4 \
  --dense-teacher-weight 0.35 \
  --max-train-queries-per-dataset 128 \
  --max-pairs-per-dataset 1000
```

After the canary passes, the next step is a full official-root surface using
the same data integrity checks as the current M310/M190 work.
