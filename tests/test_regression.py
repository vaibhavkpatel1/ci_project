# Regression suite for the RBI circulars assistant. CI runs: pytest -q tests/test_regression.py
import json
from pathlib import Path

import pytest

from rag_eval import gate, run_assertions

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))
OUTPUTS = json.loads((ROOT / "evals" / "outputs.json").read_text(encoding="utf-8"))
BASELINE = json.loads((ROOT / "evals" / "baseline.json").read_text(encoding="utf-8"))
THRESHOLDS = {"pass_rate": 0.15}


@pytest.mark.parametrize("case", [c for c in CASES if c["critical"]], ids=lambda c: c["id"])
def test_critical_case(case):
    answer = OUTPUTS[case["id"]]["answer"]
    failures = run_assertions(answer, case["assert"])
    assert not failures, f"{'; '.join(failures)} | answer: {answer[:70]!r}"


def test_quality_gate():
    passed = [not run_assertions(OUTPUTS[c["id"]]["answer"], c["assert"]) for c in CASES]
    ok, reasons = gate({"pass_rate": sum(passed) / len(passed)}, THRESHOLDS, BASELINE, max_drop=0.05)
    assert ok, "; ".join(reasons)
