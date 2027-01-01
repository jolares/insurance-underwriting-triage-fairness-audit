"""Run the referral fairness audit and write JSON plus markdown reports."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import REPORTS_RELATIVE_PATH
from src.fairness.audit import run_audit
from src.fairness.report import write_reports


def main():
    payload = run_audit(REPORTS_RELATIVE_PATH)
    write_reports(payload, REPORTS_RELATIVE_PATH)
    recommendation = payload["recommendation"]
    print(f"Wrote audit artifacts to {REPORTS_RELATIVE_PATH}")
    print(f"Recommended policy: {recommendation['policy']}")
    print(recommendation["reason"])


if __name__ == "__main__":
    main()
