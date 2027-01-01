# Policy bakeoff

Every policy uses the later queue and a 20% review budget, except where rounding is corrected by `cap_referrals`.

| Policy | Lift | Precision | Overall TPR | Industry pass | State pass |
| --- | --- | --- | --- | --- | --- |
| A_unconstrained_ranker | 2.01 | 0.433 | 41.5% | False | True |
| B_unaware_ranker | 1.91 | 0.411 | 40.2% | False | True |
| C_industry_reweighed_ranker | 1.87 | 0.404 | 37.3% | True | True |
| D_industry_equal_opportunity_thresholds | 1.82 | 0.392 | 36.9% | True | True |
| E_industry_equal_review_share | 1.76 | 0.379 | 35.7% | False | True |
| F_industry_risk_proportional_slots | 1.84 | 0.396 | 37.8% | True | True |
| G_missing_loss_run_review_share | 1.86 | 0.400 | 39.0% | True | True |

## Recommendation

Selected policy: `G_missing_loss_run_review_share`

Passed the industry and state fail rule, reviewed later claims with missing loss runs, and kept the highest labeled lift among those policies.

Passing policies: C_industry_reweighed_ranker, D_industry_equal_opportunity_thresholds, F_industry_risk_proportional_slots, G_missing_loss_run_review_share
