# Baseline fairness report

Policy A is the frozen random-forest ranker with a global 20% referral cut on the later queue.

- Later-queue referral rate: 20.0%
- Labeled holdout lift: 2.01
- Labeled precision: 0.433
- Overall TPR among later claims: 41.5%
- Primary fail rule passed: False

Score-only ranking on labeled holdout rows, independent of the queue mask:

- ROC AUC: 0.683
- Average precision: 0.429
- Lift at 20%: 1.97

## industry

- Fail rule passed: False
- Failed groups: Professional services, Retail
- TPR gap: 0.239
- Referral adverse-impact ratio: 0.391
- Bootstrap TPR gap interval: 0.198 to 0.498

Labeled holdout:

| group | n | referral_rate | claim_rate | tpr | precision | positives |
| --- | --- | --- | --- | --- | --- | --- |
| Construction | 224 | 0.308 | 0.268 | 0.533 | 0.464 | 60 |
| Hospitality | 155 | 0.194 | 0.194 | 0.333 | 0.333 | 30 |
| Manufacturing | 200 | 0.235 | 0.225 | 0.533 | 0.511 | 45 |
| Professional services | 200 | 0.130 | 0.220 | 0.295 | 0.500 | 44 |
| Retail | 216 | 0.120 | 0.157 | 0.294 | 0.385 | 34 |
| Transportation | 124 | 0.266 | 0.226 | 0.393 | 0.333 | 28 |

Later queue referral:

| group | n | referral_rate | mean_score |
| --- | --- | --- | --- |
| Construction | 965 | 0.307 | 0.512 |
| Hospitality | 598 | 0.156 | 0.439 |
| Manufacturing | 809 | 0.226 | 0.473 |
| Professional services | 746 | 0.122 | 0.425 |
| Retail | 900 | 0.118 | 0.428 |
| Transportation | 507 | 0.268 | 0.498 |

## state

- Fail rule passed: True
- Failed groups: none
- TPR gap: 0.160
- Referral adverse-impact ratio: 0.826
- Bootstrap TPR gap interval: 0.114 to 0.407

Labeled holdout:

| group | n | referral_rate | claim_rate | tpr | precision | positives |
| --- | --- | --- | --- | --- | --- | --- |
| FL | 202 | 0.183 | 0.208 | 0.476 | 0.541 | 42 |
| GA | 179 | 0.190 | 0.212 | 0.316 | 0.353 | 38 |
| NC | 173 | 0.220 | 0.225 | 0.462 | 0.474 | 39 |
| OH | 189 | 0.217 | 0.212 | 0.400 | 0.390 | 40 |
| TN | 182 | 0.209 | 0.220 | 0.425 | 0.447 | 40 |
| TX | 194 | 0.222 | 0.216 | 0.405 | 0.395 | 42 |

Later queue referral:

| group | n | referral_rate | mean_score |
| --- | --- | --- | --- |
| FL | 784 | 0.185 | 0.456 |
| GA | 738 | 0.198 | 0.460 |
| NC | 732 | 0.204 | 0.472 |
| OH | 747 | 0.201 | 0.466 |
| TN | 763 | 0.195 | 0.451 |
| TX | 761 | 0.218 | 0.471 |
