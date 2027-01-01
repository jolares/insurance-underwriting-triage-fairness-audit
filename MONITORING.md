# Referral fairness monitoring

Score every submission at queue entry. Persist the score, the referral flag, industry, state, revenue, years in business, and missingness flags. Labels arrive after the 12-month term and reporting lag.

## Cadence

- Weekly: queue volume, referral rate, missing-loss-run rate, score distribution.
- After labels mature: TPR, precision, calibration, and the fail rule on industry and state.
- After any retrain, feature change, or capacity change: rerun `scripts/run_fairness_audit.py` before the new policy is shown to underwriters.

## Alerts

- Industry or state TPR shortfall greater than 0.10 on a slice that meets the memo's minimum n.
- Later-queue referral rate outside 18% to 22%.
- Proxy reconstruction AUC for industry or state above 0.70 on a model that claims to ignore those fields.
- A rise in missing loss runs concentrated in one industry or revenue quartile.

## Human path

An underwriter can contest a referral or a non-referral. The contest record stores the queue-entry features, the score, the policy name, and the reviewer decision. Contests do not rewrite the historical label.
