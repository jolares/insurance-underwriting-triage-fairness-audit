# Referral fairness for commercial underwriting triage

A commercial insurer scores each submission when it enters the underwriting queue and refers the highest-scoring 20% for deeper review. This repository audits that ranking decision for fairness, measurement bias, and proxy risk.

The system under test is the ranking model and synthetic extract from [`insurance-underwriting-triage-ranking`](https://github.com/jolares/insurance-underwriting-triage-ranking). That repo is included here as the `vendor/insurance-underwriting-triage-ranking` submodule. The fairness decision, metrics, bakeoff, and governance artifacts are this project.

The extract has no race, sex, or other protected-class fields. The audit therefore measures industry, state, firm size, firm age, and incomplete applications. Those slices are operational groups and possible proxies. They are a prompt for legal and actuarial review.

## Problem

Underwriters cannot review every incoming file. Extra referral is delay and scrutiny. A missed later claim is lost review capacity. Fairness work starts from that operating decision. Decline, price, and bind are separate harms and stay outside the ranker.

The harm memo, fail rule, and audit groups are fixed in [`HARM_MEMO.md`](HARM_MEMO.md) before the holdout bakeoff.

## Data

All data is synthetic. The extract snapshot is 2025-12-01. The tables and ranking helpers live in the triage submodule.

| Table | Grain | Rows |
| --- | --- | --- |
| `applications.csv` | One commercial submission | 9,200 |
| `claims.csv` | One recorded claim | 1,695 |

The data dictionary is in [`vendor/insurance-underwriting-triage-ranking/data/queue_claim_risk/2025-12-01/README.md`](vendor/insurance-underwriting-triage-ranking/data/queue_claim_risk/2025-12-01/README.md). Labels exist only for mature bound policies: a 12-month term plus the observed maximum reporting lag of 84 days. Declined, withdrawn, and immature rows stay unlabeled.

## Method

- Freeze a point-in-time random-forest ranker on mature submissions before 2024-01-01.
- Score every later-queue submission, including unlabeled files, and refer 20%.
- Measure selection into labels, missingness, and historical referral by slice.
- Translate classification fairness metrics into ranking-under-capacity analogues: group referral rate, TPR among later claims, calibration, adverse-impact ratio, and similar-risk pairs.
- Probe capacity, missing loss runs, and proxy reconstruction after dropping industry and state.
- Compare mitigations that keep the 20% review budget: unawareness, industry reweighing, equal-opportunity thresholds, equal review share, risk-proportional slots, and a missing-loss-run review reserve.

Primary groups are industry and state. A primary group fails when a labeled holdout slice has at least 40 rows and 15 later claims, and its TPR is more than 0.10 below the overall labeled TPR.

## Results

Run `python scripts/run_fairness_audit.py` to refresh the tables. The saved reports live in [`reports/fairness/`](reports/fairness/). The fairness card is [`FAIRNESS_CARD.md`](FAIRNESS_CARD.md). Monitoring rules are in [`MONITORING.md`](MONITORING.md).

The unconstrained ranker failed the industry rule. Professional services TPR was 29.5% and Retail TPR was 29.4%, against an overall TPR of 41.5%. State passed. Missing-loss-run TPR was 0.0%. Dropping industry and state left industry reconstruction AUC at 0.83 and did not repair the industry gap.

The selected policy is `G_missing_loss_run_review_share`. It passed the industry and state rule, raised missing-loss-run TPR to 26.3%, and kept labeled lift at 1.86. Retail TPR stayed 29.4%. The fairness card treats that as a conditional choice.

## Repository layout

```text
HARM_MEMO.md
FAIRNESS_CARD.md
MONITORING.md
requirements.txt
scripts/run_fairness_audit.py
src/
    config.py
    fairness/
vendor/insurance-underwriting-triage-ranking/
reports/fairness/
tests/
.github/workflows/tests.yml
```

## Setup

Python 3.11 is the version used for the saved audit run.

```bash
git clone --recurse-submodules https://github.com/jolares/insurance-underwriting-triage-fairness-audit.git
cd insurance-underwriting-triage-fairness-audit
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python scripts/run_fairness_audit.py
```

If the repo was cloned without submodules, run `git submodule update --init --recursive`.

## Limitations

TPR and precision speak for mature bound holdout files. Referral rates are also reported on the full later queue. The data is synthetic. The relationships support a methods case study. They are not a production commercial book.

A pass on the pre-registered fail rule can come from lowering overall TPR while a previously short group keeps the same TPR. The fairness card records that case when it happens.

## References

- IBM [AI Fairness 360](https://aif360.res.ibm.com/): lifecycle metrics and mitigation methods, including reweighing.
- Google [What-If Tool](https://pair-code.github.io/what-if-tool/): slice analysis, counterfactual comparison, and operating-point checks, rebuilt here as a saved harness.
- Georgia Tech [CS 6603: AI, Ethics, and Society](https://omscs.gatech.edu/cs-6603-ai-ethics-and-society): sampling bias, causation versus correlation, and ethics versus law.
- UC Berkeley [Algorithmic Fairness and Opacity Lecture Series](https://www.ischool.berkeley.edu/events/algorithmic-fairness): opacity, proxies, and the gap between a passing metric and a contestable desk process.
- Kamiran and Calders, 2012: data preprocessing without discrimination.
- New York DFS Circular Letter No. 7 (2024): proxy assessment and disproportionate-effect review in insurance underwriting.

## License

MIT. See [LICENSE](LICENSE).
