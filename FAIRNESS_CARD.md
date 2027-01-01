# Fairness card: referral policy G

| | |
| --- | --- |
| System | Queue-entry commercial underwriting ranker |
| Decision | Refer the top 20% of the later queue for deeper review |
| Policy | `G_missing_loss_run_review_share` |
| Ranker | Frozen random forest trained on mature submissions before 2024-01-01 |
| Holdout | Later queue from 2024 onward: 4,525 submissions, 1,119 mature labeled rows |
| Data | Synthetic extract dated 2025-12-01 |

## Intended use

The score ranks files for human review. It does not decline, price, or bind. Policy G keeps the frozen scores and reserves 20% of missing-loss-run files a place in the review budget. Remaining slots go to the highest remaining scores.

## Baseline finding

The unconstrained ranker referred 20% of the later queue. On labeled holdout rows, lift was 2.01 and overall TPR among later claims was 41.5%. Industry failed the pre-registered rule:

- Professional services TPR: 29.5%
- Retail TPR: 29.4%
- Construction and Manufacturing TPR: 53.3%

State passed. Georgia TPR was 31.6%, just inside the 0.10 shortfall band. Files with missing loss runs had labeled TPR 0.0 on 19 later claims.

## Bakeoff

| Policy | Lift | Overall TPR | Industry pass | Missing-loss-run TPR |
| --- | --- | --- | --- | --- |
| A unconstrained ranker | 2.01 | 41.5% | No | 0.0% |
| B unaware ranker | 1.91 | 40.2% | No | 0.0% |
| C industry reweighing | 1.87 | 37.3% | Yes | 0.0% |
| D industry equal-opportunity thresholds | 1.82 | 36.9% | Yes | 0.0% |
| E industry equal review share | 1.76 | 35.7% | No | 0.0% |
| F industry risk-proportional slots | 1.84 | 37.8% | Yes | 0.0% |
| G missing-loss-run review share | 1.86 | 39.0% | Yes | 26.3% |

C, D, and F passed the industry rule while leaving missing-loss-run TPR at 0. Retail TPR stayed 29.4% under every policy. Several industry passes came from a lower overall TPR, which shrinks the shortfall without catching more Retail claims.

## Why G was selected

G is the only policy that passed the industry and state fail rule and reviewed later claims with missing loss runs. Labeled lift is 1.86, below the unconstrained 2.01.

This is a conditional operating choice. Retail TPR remains 29.4%. Professional services TPR remains 29.5%. The industry TPR gap remains 0.239. G repairs the missing-loss-run hole. It does not repair Retail claim capture.

## Unawareness check

Dropping industry, state, and the industry claim-rate feature left industry reconstruction AUC at 0.83. State reconstruction AUC fell to 0.54. Fairness through unawareness failed as a control for industry and did not repair the industry TPR gap.

## What-if notes

- Similar-risk neighbor pairs disagreed on referral about 11% of the time for both industry and state.
- Ranking only labeled holdout rows never referred a missing-loss-run file at 20% capacity.
- Capacity 10% raises labeled precision and drops recall. Capacity 30% does the reverse.

## Limits

The extract has no protected-class fields. Industry, state, size, age, and missingness are operational slices and possible proxies. Labels cover mature bound policies only. The data is synthetic.

A production pilot still needs a human path for contested referrals, monitoring after labels mature, and a separate review of declined files.
