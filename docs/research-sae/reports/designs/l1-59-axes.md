# L1.59: separate intent contrast from a common winner

L1.58 leaves a gap even with strong span coverage. Use only the
known FIT 14,987 dual rows and L1.57 frozen definitions; no new
panels or parameters. Replay block 1 then the full pool. Attribute
the differences from L1.50 to crossed-family projection, from
crossed-family projection to L1.55 and to the same-slate projection,
and from L1.50 directly to L1.55. No access to extra labels or
online reranking. No model is promoted on this counterfactual.

For margins m0 and m1 oriented toward opposite products, C=(m0+m1)/2
and B=(m0-m1)/2. Joint correctness is C>|B| and net orientation is
sign(C) on abs(C)>abs(B), zero otherwise. Replace either C or B
and average both insertion orders. Preserve raw endpoint ties. Use
two score units: divide all margins in a system by the system-wide
dual RMS; or divide each query's margins by the standard deviation
of that system's scores on that query's teacher-visible support
excluding both family buckets, falling back to global RMS for fewer
than three rows or tiny spread. The global RMS describes this panel;
neither scale is a serving rule. Supply component and linked paired
intervals, pooled and outside-largest. Only pursue a dominant axis
if component effects on wins and net point in the same direction
across both units. Otherwise address both axes with a joint loss.
