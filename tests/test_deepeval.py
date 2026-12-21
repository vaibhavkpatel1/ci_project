# Optional: the same idea with DeepEval metrics and an LLM judge (slow).
# Run: RUN_DEEPEVAL=1 deepeval test run tests/test_deepeval.py   (or: RUN_DEEPEVAL=1 pytest tests/test_deepeval.py)
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_DEEPEVAL") != "1", reason="set RUN_DEEPEVAL=1 to run")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("gid", ["g02", "g11"])
def test_correct_and_faithful(gid):
    from deepeval import assert_test
    from deepeval.metrics import FaithfulnessMetric, GEval
    from deepeval.models import OllamaModel
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    judge = OllamaModel(model=os.environ.get("JUDGE_MODEL", "qwen2.5:1.5b"),
                        base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"), temperature=0)
    correctness = GEval(name="Correctness", model=judge, threshold=0.6,
                        criteria="Does the actual output state the same key facts as the expected output, without contradicting it?",
                        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT])
    faithful = FaithfulnessMetric(threshold=0.7, model=judge)
    golden = {g["id"]: g for g in json.loads((ROOT / "evals" / "golden.json").read_text(encoding="utf-8"))}
    output = json.loads((ROOT / "evals" / "outputs.json").read_text(encoding="utf-8"))[gid]
    case = LLMTestCase(input=golden[gid]["question"], actual_output=output["answer"],
                       expected_output=golden[gid]["reference"], retrieval_context=output["contexts"])
    assert_test(case, [correctness, faithful])
