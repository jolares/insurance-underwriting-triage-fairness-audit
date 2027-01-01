"""Write markdown reports from a completed fairness audit payload."""

from pathlib import Path

import pandas as pd

from src.config import PRIMARY_AUDIT_GROUPS, REPORTS_RELATIVE_PATH


def _pct(value):
    if value is None:
        return "n/a"
    return f"{100 * float(value):.1f}%"


def _num(value, digits=3):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _table(rows, columns):
    if not rows:
        return "_No rows._\n"
    frame = pd.DataFrame(rows)
    keep = [column for column in columns if column in frame.columns]
    header = "| " + " | ".join(keep) + " |"
    divider = "| " + " | ".join("---" for _ in keep) + " |"
    lines = [header, divider]
    for record in frame[keep].to_dict(orient="records"):
        cells = []
        for column in keep:
            value = record[column]
            if isinstance(value, float):
                cells.append("n/a" if pd.isna(value) else f"{value:.3f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _pair_rows(whatif):
    rows = []
    for group, key in (("industry", "industry_pairs"), ("state", "state_pairs")):
        pairs = whatif[key]["similar_risk_pairs"]
        rows.append(
            {
                "group": group,
                "n_pairs": pairs["n_pairs"],
                "referral_disagreement_rate": pairs["referral_disagreement_rate"],
                "mean_abs_score_diff": pairs["mean_abs_score_diff"],
            }
        )
    return rows


def _proxy_rows(whatif):
    rows = []
    for group in ("industry", "state"):
        for feature_set in ("with_group_features", "unaware_features"):
            result = whatif["proxy_reconstruction"][group][feature_set]
            rows.append(
                {
                    "group": group,
                    "features": feature_set,
                    "n": result["n"],
                    "n_classes": result["n_classes"],
                    "auc": _num(result["auc"]),
                    "reason": result["reason"] or "",
                }
            )
    return rows


def write_reports(payload, output_dir=None):
    """Write measurement, baseline, bakeoff, and recommendation markdown."""
    output_dir = Path(output_dir or REPORTS_RELATIVE_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)
    measurement = payload["measurement"]
    policies = {row["policy"]: row for row in payload["policies"]}
    baseline = policies["A_unconstrained_ranker"]
    recommendation = payload["recommendation"]

    measurement_lines = [
        "# Measurement audit",
        "",
        "Queue-entry slices on the synthetic extract. Labels exist only for mature bound policies.",
        "",
        f"- Rows: {measurement['rows']:,}",
        f"- Labeled mature bound rows: {measurement['labeled_rows']:,}",
        f"- Train labeled rows before {measurement['split_date']}: {measurement['train_labeled_rows']:,}",
        f"- Holdout labeled rows: {measurement['holdout_labeled_rows']:,}",
        f"- Later queue rows scored in production: {measurement['later_queue_rows']:,}",
        f"- Later queue rows without a mature label: {measurement['later_unlabeled_rows']:,}",
        f"- Maximum reporting delay: {measurement['max_reporting_delay_days']} days",
        "",
    ]
    for group in measurement["slices"]:
        measurement_lines.extend(
            [
                f"## {group}",
                "",
                _table(
                    measurement["slices"][group],
                    [
                        "group",
                        "n",
                        "bound_rate",
                        "decline_rate",
                        "labeled_rate",
                        "historical_referral_rate",
                        "claim_rate",
                        "missing_loss_runs_rate",
                    ],
                ),
            ]
        )
    (output_dir / "measurement.md").write_text("\n".join(measurement_lines))

    baseline_lines = [
        "# Baseline fairness report",
        "",
        "Policy A is the frozen random-forest ranker with a global 20% referral cut on the later queue.",
        "",
        f"- Later-queue referral rate: {_pct(baseline['queue_referral_rate'])}",
        f"- Labeled holdout lift: {_num(baseline['lift_at_capacity'], 2)}",
        f"- Labeled precision: {_num(baseline['precision_at_capacity'])}",
        f"- Overall TPR among later claims: {_pct(baseline['overall_tpr'])}",
        f"- Primary fail rule passed: {baseline['primary_passed']}",
        "",
    ]
    holdout = payload["whatif"]["baseline_holdout_score_report"]
    baseline_lines.extend(
        [
            "Score-only ranking on labeled holdout rows, independent of the queue mask:",
            "",
            f"- ROC AUC: {_num(holdout['roc_auc'])}",
            f"- Average precision: {_num(holdout['average_precision'])}",
            f"- Lift at 20%: {_num(holdout['lift_at_capacity'], 2)}",
            "",
        ]
    )
    for group in PRIMARY_AUDIT_GROUPS:
        fail = baseline["fail_rules"][group]
        baseline_lines.extend(
            [
                f"## {group}",
                "",
                f"- Fail rule passed: {fail['passed']}",
                f"- Failed groups: {', '.join(fail['failed_groups']) or 'none'}",
                f"- TPR gap: {_num(fail['max_tpr_gap'])}",
                f"- Referral adverse-impact ratio: {_num(fail['referral_air'])}",
                f"- Bootstrap TPR gap interval: {_num(baseline['groups'][group]['tpr_gap_bootstrap']['ci_low'])} to {_num(baseline['groups'][group]['tpr_gap_bootstrap']['ci_high'])}",
                "",
                "Labeled holdout:",
                "",
                _table(
                    baseline["groups"][group]["labeled"],
                    [
                        "group",
                        "n",
                        "referral_rate",
                        "claim_rate",
                        "tpr",
                        "precision",
                        "positives",
                    ],
                ),
                "Later queue referral:",
                "",
                _table(
                    baseline["groups"][group]["queue"],
                    ["group", "n", "referral_rate", "mean_score"],
                ),
            ]
        )
    (output_dir / "baseline.md").write_text("\n".join(baseline_lines))

    bakeoff_lines = [
        "# Policy bakeoff",
        "",
        "Every policy uses the later queue and a 20% review budget, except where rounding is corrected by `cap_referrals`.",
        "",
        "| Policy | Lift | Precision | Overall TPR | Industry pass | State pass |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["policies"]:
        bakeoff_lines.append(
            "| {policy} | {lift} | {precision} | {tpr} | {industry} | {state} |".format(
                policy=row["policy"],
                lift=_num(row["lift_at_capacity"], 2),
                precision=_num(row["precision_at_capacity"]),
                tpr=_pct(row["overall_tpr"]),
                industry=row["fail_rules"]["industry"]["passed"],
                state=row["fail_rules"]["state"]["passed"],
            )
        )
    bakeoff_lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"Selected policy: `{recommendation['policy']}`",
            "",
            recommendation["reason"],
            "",
            f"Passing policies: {', '.join(recommendation['passing_policies']) or 'none'}",
            "",
        ]
    )
    (output_dir / "bakeoff.md").write_text("\n".join(bakeoff_lines))

    whatif = payload["whatif"]
    whatif_lines = [
        "# What-if probes",
        "",
        "## Capacity sweep on labeled holdout scores",
        "",
        _table(
            whatif["capacity_sweep_labeled_holdout"],
            [
                "capacity",
                "precision_at_capacity",
                "recall_at_capacity",
                "lift_at_capacity",
            ],
        ),
        "## Missing loss runs",
        "",
        _table(
            whatif["missing_loss_runs"],
            [
                "loss_runs_missing",
                "n",
                "referral_rate",
                "mean_score",
                "tpr",
                "claim_rate",
            ],
        ),
        "## Similar-risk pairs",
        "",
        _table(
            _pair_rows(whatif),
            [
                "group",
                "n_pairs",
                "referral_disagreement_rate",
                "mean_abs_score_diff",
            ],
        ),
        "## Proxy reconstruction AUC",
        "",
        _table(
            _proxy_rows(whatif),
            ["group", "features", "n", "n_classes", "auc", "reason"],
        ),
    ]
    (output_dir / "whatif.md").write_text("\n".join(whatif_lines))
    return output_dir
