# L1.42: did transductive mining recover already-seen intent?

Historical diagnostic only. Reproduce L1.41 transductive and strict
mining. For each target and its independently chosen sparse nearest
neighbor, block all queries that occur on either document in any
historical reversal. Mine the same maximum sum assignment using the
remaining bank. This arm is still transductive and uses judged
identities for exclusion. Do not call the remaining queries same-topic.
Pair with a random deletion of the same cardinality from the same
block (8 independent deletion seeds; average outcomes before paired
intervals). Count how many selected query IDs actually occur on the
target or peer. Also exclude only direct target queries to measure
indirect exposure through the peer.

Report strict joint wins, net, component and linked changes, and exact
replay counts. This is not a new candidate or an independent test.
If targeted deletion removes the transductive improvement, prioritize
generating direct intent contrasts over simply enlarging the bank.
