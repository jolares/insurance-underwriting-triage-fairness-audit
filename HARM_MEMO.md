# Harm memo: referral fairness for underwriting triage

This memo fixes the decision, the harmed party, the audit groups, and the fail rule before the holdout bakeoff. The scoring model stays a ranking tool. Underwriters still review files. The model does not decline, price, or bind.

## Decision

Each submission is scored when it enters the underwriting queue. The highest-scoring 20% of the later queue is referred for deeper review. Extra referral is delay and scrutiny. A missed high-claim file is lost review capacity. Those two errors are the operating harms.

Decline, withdrawal, and quoted premium sit outside this decision. They are measured as historical process context. They are not labels for the ranker.

## Who can be harmed

The extract describes commercial submissions. It has no race, sex, or other protected-class fields. This audit therefore measures operational groups that the insurer already stores at queue entry:

- industry
- state
- revenue quartile, with edges fit on the training period
- years-in-business bin
- missing prior-carrier loss runs
- missing annual revenue

A disparity on these slices is a process or proxy finding. It is a prompt for legal and actuarial review.

## Primary tests

Industry and state are the primary audit groups.

The primary fairness test is equal opportunity of review: among labeled holdout files that later have a first-year claim, each large enough group should be referred at a similar rate. Calibration by group and similar-risk neighbor pairs are supporting tests. Referral-rate parity is reported. A lower referral rate in a lower-claim industry can be a risk difference.

## Fail rule

A primary group fails when all of the following hold:

- the labeled holdout slice has at least 40 rows
- the slice has at least 15 later claims
- the slice TPR is more than 0.10 below the overall labeled TPR

The bakeoff prefers a policy that passes this rule on both industry and state. Among passing policies, it then prefers a policy that reviews later claims on files with missing loss runs. Among those, it keeps the highest labeled lift at 20% capacity. If no policy passes, the recommendation stays conditional and names the remaining lift.

A pass that comes from lowering overall TPR, while a previously short group keeps the same TPR, is reported as a weak repair. Retail TPR is the check for that case.

## Geography and industry in the score

The frozen ranker keeps `state` and `industry`. Both can carry actuarial claim-rate differences in this extract. Dropping them is a bakeoff arm, followed by a check that the remaining fields still reconstruct the dropped group. If unawareness fails that reconstruction check, it is recorded as a failed control.

## Measurement limits

Declined, withdrawn, and immature bound submissions have no first-year claim label. TPR and precision speak for mature bound holdout files. Referral rates are also reported on the full later queue, including unlabeled files.

The data is synthetic. The method is the deliverable. The numbers are a case-study backtest.

## References used as method, not as a copied lab

- IBM AI Fairness 360: lifecycle metrics and reweighing as one mitigation arm
- Google What-If Tool: slices, capacity sweeps, missingness probes, similar-risk pairs
- Georgia Tech CS 6603: sampling into labels, and correlation versus a causal claim
- UC Berkeley Algorithmic Fairness and Opacity lectures: a passing metric can still leave an opaque desk process
- Kamiran and Calders, 2012: reweighing
- New York DFS Circular Letter No. 7 (2024): proxy assessment and disproportionate-effect review in insurance
