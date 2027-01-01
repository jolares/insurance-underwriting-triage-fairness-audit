"""Referral fairness audit helpers.

Ranking data, labels, features, and evaluation live in the
`insurance-underwriting-triage-ranking` submodule under `vendor/`.
"""

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
TRIAGE_ROOT = _REPO_ROOT / "vendor" / "insurance-underwriting-triage-ranking"
_TRIAGE_SRC = TRIAGE_ROOT / "src"


def _attach_triage_helpers():
    """Load ranking helpers from the triage submodule into this package."""
    required = [
        _TRIAGE_SRC / "data.py",
        _TRIAGE_SRC / "labels.py",
        _TRIAGE_SRC / "features.py",
        _TRIAGE_SRC / "evaluate.py",
        TRIAGE_ROOT / "data" / "queue_claim_risk" / "2025-12-01" / "applications.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Could not find the underwriting triage system under test. "
            "Clone with `git clone --recurse-submodules` or run "
            "`git submodule update --init --recursive`."
        )
    triage_src = str(_TRIAGE_SRC)
    if triage_src not in __path__:
        __path__.append(triage_src)


_attach_triage_helpers()
