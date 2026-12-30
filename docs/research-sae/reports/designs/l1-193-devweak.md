# L1.193: is a native two-intent test possible?

Only L1.22 DEV, first the stored 128-unit pilot then its complement.
Use the catalog's original order, never open the other panels. Check
all 12,242 shared-item pairs, 50 opposed rows and 32 opposed units.
Always drop a whole dyad if any pair of shared products has strictly
opposite preferences. Require exactly one strict human comparison
and one tied comparison on the same pair. Take the first eligible
pair in catalog order per unit without using scores. Do not count
other pairs as independent. Record roster hashes, not identities.
Retain all strict orientations including lower grades.

For this pilot only, use frozen Q64 x D384 scores on shared products.
Orient A over B according to the strict side and keep the same product
order on the tied side. Test whether margin(strict) - margin(tied) > 0,
with half credit at zero. Also count a strict-only vote, and votes
where both margins have the same nonzero sign. The latter isolate
cases in which a winner-only contrast cannot distinguish intent.
Never promote a student or choose score weights from this pilot.

Resource gate: at least 256 unused DEV units after the exclusions
above (worst-case independent binary SE <= 3.125 pp; not a guarantee
of actual independence), and at least 10 pilot units with replayable
finite scores. If supported, lock a nonpilot two-intent diagnostic
before encoding. This measures an observable within-model relation,
not sign transfer, joint reversal accuracy or a generalization result.
