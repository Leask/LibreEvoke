# L1.109: can an entire gradient transfer when individual wins cannot?

Historical FIT only. Reuse the two fixed L1.105 family halves; block 1
then five blocks. Independent deployment and fresh confirmation are out
of scope. No target-half label or document is used to choose an action.
This is personalized, privileged evidence, not a student.

On the unique strict sides of L1.108 let m = winning score minus losing
score with that fold's L1.50 weights. Set t to the training-only RMS
margin over within-half sides. For each allowed L1.101 move let d be
the margin increment. Measure the direction of decreasing logistic loss:

    g = mean over source pairs of sigmoid(-m/t) * d / t

The label-free term uses sigmoid(-m/t) - 1/2 instead (the expectation
under unbiased coin-flip preferences); it still knows the compared
products. The remainder is the pure sign term. Center each action
vector within the same outgoing slot's legal entrants. Report cosine
and mean product across halves, including zero vectors as zero. The
expected dot and cosine under entrant permutation per removal are zero.
Record both directions of label-free source against full target,
and pure sign self-alignment. Require positive full cosine and dot
above corresponding label-free-to-full values by query, component,
and outside fold 0. Do not exclude queries with insufficient signal.

Then select with the *uncentered* full gradient (whole action must
help vs no move), uniformly among positive maxima. Integrate actual
one-step rankings across ties as L1.107, not averaging scores. Compare
with first, deletion, uniform legal, same outgoing with uniform legal
entry (the expected shuffled entrant), and same outgoing with matched
expected training DF. Record the true change in opposite-half logistic
loss for the policy and the matched controls. Require lower loss vs
no move and both matched controls, pooled and by component and outside
fold 0. Average directions first within query; missing effects are zero.

Before imitating discrete actions require both diagnostics, dual W and P
up pooled and component vs no move, tied deletion, legal, same and cost,
both up pooled outside zero vs no move, and ordinary and same-winner
not worse pooled or component vs no move. If directions alone transfer,
do not turn the maximum into a label. Use only justified, continuous
group targets. If even the direction fails, retire this supervision.
