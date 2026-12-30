# L1.67: frozen full token basis on both sides

This is a preparation step, not a new ranking result. L1.9 used a
48-dimensional random projection plus neighbors and summary statistics;
L1.27 sketched atom directions; L1.53 only localized peaks to title roles.
Instead extract the unprojected 768-dimensional head input of the
first maximizing token, so a shared gate can be fitted without changing
the encoder backbone, support or retrieval operation. No text pairs
are encoded together.

Verify the pinned L1.9 encoder and original Q64/D384. Replay the two
sides separately with the exact same prompts, masks and first-tie rule.
Use identity rather than Gaussian projection. Transfer by atom ID only
on the same input. Cache one FP16 hidden vector per distinct referenced
peak token, a compact token index per posting and owner index per token.
Unreproduced atoms remain present with a missing token flag: no change
to their score. Save this intermediate only in the isolated Rio
research directory with checksummed provenance. No raw texts in results.

Use historical FIT block 1 dual endpoints, then all FIT sources.
Require >=99% ID and weight coverage per side, no owner crossing and
finite nonzero token inputs. Verify zero intervention against the old
scores exactly. Before learning, distinguish within-document effects
from whole-document priors, include a within-item permutation control
and a lower-dimensional ablation. No former or new holdout labels.
