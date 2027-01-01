# Measurement audit

Queue-entry slices on the synthetic extract. Labels exist only for mature bound policies.

- Rows: 9,200
- Labeled mature bound rows: 4,497
- Train labeled rows before 2024-01-01: 3,378
- Holdout labeled rows: 1,119
- Later queue rows scored in production: 4,525
- Later queue rows without a mature label: 3,406
- Maximum reporting delay: 84 days

## industry

| group | n | bound_rate | decline_rate | labeled_rate | historical_referral_rate | claim_rate | missing_loss_runs_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Construction | 1948 | 0.689 | 0.230 | 0.469 | 0.495 | 0.258 | 0.095 |
| Hospitality | 1181 | 0.727 | 0.200 | 0.482 | 0.363 | 0.178 | 0.099 |
| Manufacturing | 1709 | 0.720 | 0.202 | 0.501 | 0.417 | 0.214 | 0.098 |
| Professional services | 1514 | 0.758 | 0.192 | 0.510 | 0.341 | 0.198 | 0.108 |
| Retail | 1859 | 0.751 | 0.190 | 0.509 | 0.317 | 0.147 | 0.102 |
| Transportation | 989 | 0.674 | 0.241 | 0.445 | 0.463 | 0.245 | 0.084 |

## state

| group | n | bound_rate | decline_rate | labeled_rate | historical_referral_rate | claim_rate | missing_loss_runs_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FL | 1574 | 0.720 | 0.208 | 0.487 | 0.407 | 0.190 | 0.102 |
| GA | 1504 | 0.712 | 0.216 | 0.483 | 0.381 | 0.191 | 0.102 |
| NC | 1486 | 0.723 | 0.209 | 0.483 | 0.409 | 0.230 | 0.106 |
| OH | 1537 | 0.729 | 0.202 | 0.504 | 0.391 | 0.195 | 0.086 |
| TN | 1516 | 0.722 | 0.210 | 0.476 | 0.406 | 0.201 | 0.094 |
| TX | 1583 | 0.726 | 0.202 | 0.500 | 0.399 | 0.220 | 0.102 |

## revenue_quartile

| group | n | bound_rate | decline_rate | labeled_rate | historical_referral_rate | claim_rate | missing_loss_runs_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <missing> | 679 | 0.744 | 0.191 | 0.518 | 0.396 | 0.205 | 0.102 |
| Q1 | 2076 | 0.736 | 0.202 | 0.487 | 0.404 | 0.149 | 0.100 |
| Q2 | 2090 | 0.720 | 0.211 | 0.501 | 0.398 | 0.182 | 0.091 |
| Q3 | 2224 | 0.706 | 0.213 | 0.477 | 0.404 | 0.229 | 0.095 |
| Q4 | 2131 | 0.720 | 0.210 | 0.482 | 0.391 | 0.257 | 0.107 |

## age_bin

| group | n | bound_rate | decline_rate | labeled_rate | historical_referral_rate | claim_rate | missing_loss_runs_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0-2 | 486 | 0.716 | 0.206 | 0.494 | 0.409 | 0.208 | 0.113 |
| 11-20 | 2267 | 0.720 | 0.205 | 0.487 | 0.386 | 0.200 | 0.099 |
| 21+ | 4581 | 0.725 | 0.207 | 0.495 | 0.405 | 0.194 | 0.095 |
| 3-5 | 703 | 0.737 | 0.191 | 0.472 | 0.401 | 0.217 | 0.121 |
| 6-10 | 1163 | 0.708 | 0.229 | 0.474 | 0.395 | 0.247 | 0.091 |

## loss_runs_missing

| group | n | bound_rate | decline_rate | labeled_rate | historical_referral_rate | claim_rate | missing_loss_runs_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 8293 | 0.723 | 0.205 | 0.489 | 0.397 | 0.209 | 0.000 |
| 1 | 907 | 0.714 | 0.229 | 0.483 | 0.415 | 0.162 | 1.000 |

## revenue_missing

| group | n | bound_rate | decline_rate | labeled_rate | historical_referral_rate | claim_rate | missing_loss_runs_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 8524 | 0.720 | 0.209 | 0.487 | 0.399 | 0.204 | 0.099 |
| 1 | 676 | 0.743 | 0.192 | 0.518 | 0.396 | 0.206 | 0.099 |
