# Runs the system on every golden question and saves the outputs for the tests. Needs Ollama.
#   python run_evals.py                    -> evals/outputs.json
#   python run_evals.py --update-baseline  -> also accept this run's pass rate as the new baseline
import json
import sys
from pathlib import Path

from rag_eval import run_assertions
from rag_system import rag_answer

ROOT = Path(__file__).resolve().parent
golden = json.loads((ROOT / "evals" / "golden.json").read_text(encoding="utf-8"))
cases = json.loads((ROOT / "evals" / "cases.json").read_text(encoding="utf-8"))
outputs = {}
for item in golden:
    outputs[item["id"]] = rag_answer(item["question"])
    print(item["id"], outputs[item["id"]]["answer"][:80])
(ROOT / "evals" / "outputs.json").write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")

passed = [not run_assertions(outputs[c["id"]]["answer"], c["assert"]) for c in cases]
pass_rate = sum(passed) / len(passed)
print(f"pass rate {pass_rate:.2f}")
if "--update-baseline" in sys.argv:
    (ROOT / "evals" / "baseline.json").write_text(json.dumps({"pass_rate": pass_rate}, indent=2), encoding="utf-8")
    print("saved as the new baseline: commit evals/baseline.json")
