# L1.203: can a relative mass curve transfer reversal supervision?

L1.198 found common product imbalance can fall without learning
interaction. L1.202 makes 512 extra human reversals available without
reusing any US outcome. Test whether weak versus strong query weights
have transferable value. Do not assume an atom means the same thing
across languages. The function sees one query only, without locale,
product, alternative intent, vocabulary ID or reranking.

Order Q64 by increasing weight. Each tied value occupies the interval
of its combined share of query mass in [0,1]. Average the first three
nonconstant Legendre polynomials over that interval after mapping to
[-1,1], divide by sqrt(3), and call the vector f. Train one global
three-vector b of norm at most one. Multiply each weight by
1 + 0.25 f dot b, then cast to FP16. The polynomials have zero integral,
so this preserves mass before rounding and caps relative movement at
25%. Do not change posting membership, document or lexical scores.

Condition two independent logistic preferences on choosing opposite
winners. The log odds of the indicated assignment against its reverse
are the sum of both signed margins divided by temperature. This is a
training surrogate, not a claim about rater probabilities. Use only
unadjusted semantic inner products to fit. Temperature is the RMS of
the initial sum within each TRAIN source. With the support fixed, the
pre-round logit is affine in b. Minimize mean binary log loss plus
0.01 times half squared norm. Run 64 full-batch projected steps from
zero, step size reciprocal to a global Hessian norm bound. No search.

- Bridge: the two fixed 256-unit prefixes from L1.202, true orientation.
- Neutral: identical examples, target 0.5.
- Random: same examples, seed 120301, randomly flip half in each market.
- Domestic: 512 US dual rows without replacement from each TRAIN
  complement, seed 120301 plus held fold. Match examples and updates,
  not the number of independent questions. Count reuse explicitly.

Pilot existing FIT fold 1. Require exact replay before archiving five
folds. L1.153 paired zero, frozen lexical and document transforms.
Require stricter dual wins AND wins minus both-wrong by count, component
and link versus every control, including hard, eligible and eligible
null, overall and outside block zero. Preserve ordinary and agreement
wins by the same views versus live, soft and lexical. Require unchanged
per-query support and posting visits. Training loss and directional
accuracy are diagnostics only. Do not use this development screen as
confirmation. Leave both sealed panels closed.
