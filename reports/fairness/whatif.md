# What-if probes

## Capacity sweep on labeled holdout scores

| capacity | precision_at_capacity | recall_at_capacity | lift_at_capacity |
| --- | --- | --- | --- |
| 0.100 | 0.527 | 0.245 | 2.446 |
| 0.200 | 0.424 | 0.394 | 1.969 |
| 0.300 | 0.348 | 0.485 | 1.617 |

## Missing loss runs

| loss_runs_missing | n | referral_rate | mean_score | tpr | claim_rate |
| --- | --- | --- | --- | --- | --- |
| False | 1018 | 0.220 | 0.474 | 0.428 | 0.218 |
| True | 101 | 0.000 | 0.429 | 0.000 | 0.188 |

## Similar-risk pairs

| group | n_pairs | referral_disagreement_rate | mean_abs_score_diff |
| --- | --- | --- | --- |
| industry | 1119 | 0.112 | 0.055 |
| state | 1119 | 0.113 | 0.052 |

## Proxy reconstruction AUC

| group | features | n | n_classes | auc | reason |
| --- | --- | --- | --- | --- | --- |
| industry | with_group_features | 3378 | 6 | 1.000 |  |
| industry | unaware_features | 3378 | 6 | 0.830 |  |
| state | with_group_features | 3378 | 6 | 1.000 |  |
| state | unaware_features | 3378 | 6 | 0.544 |  |
