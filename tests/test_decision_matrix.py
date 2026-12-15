"""Decision-matrix tests: pure logic, no models or GPU needed."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agents"))
os.environ.setdefault("SENTINEL_LOGS", os.path.join(os.path.dirname(__file__), "_logs"))

from action_agent import decide_action  # noqa: E402

CASES = [
    ("HIGH", 0.95, "AUTO_TAKEDOWN", False, False),
    ("HIGH", 0.60, "URGENT_HUMAN_REVIEW", True, True),
    ("MEDIUM", 0.80, "HUMAN_REVIEW", True, False),
    ("MEDIUM", 0.50, "LOW_PRIORITY_REVIEW", True, True),
    ("LOW", 0.90, "LOG_ONLY", False, False),
    ("NONE", 0.00, "PASS", False, False),
]


def test_matrix():
    for sev, conf, action, queued, recheck in CASES:
        d = decide_action({"severity": sev, "confidence": conf})
        assert (d["action"], d["queued_for_review"], d["needs_recheck"]) == (action, queued, recheck)


def test_missing_fields_pass():
    assert decide_action({})["action"] == "PASS"
