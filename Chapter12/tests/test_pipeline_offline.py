"""
端到端编排的离线测试：假 Agent + 假评委，不访问网络。

验证 DataGenerationEvaluationTool 能把
生成 -> 校验 -> 评委 -> 胜率 -> 门禁 -> 报告 串起来，
并且产物落在指定的输出目录。
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.benchmarks.data_generation import data_generation_evaluation_tool as mod


PROBLEM_JSON = (
    '{"problem": "Let n be a positive integer. Find the smallest n such that n^2 + 1 is divisible by 5.", '
    '"answer": 2, "solution": "Checking n=1 gives 2, n=2 gives 5, so n=2 works. The answer is 2."}'
)
JUDGE_JSON = '{"correctness": 4, "clarity": 4, "difficulty_match": 3, "completeness": 4, "comments": "ok"}'
COMPARE_JSON = '{"winner": "Tie", "reason": "similar quality"}'


class FakeAgent:
    name = "fake-generator"

    def __init__(self):
        self.prompts = []

    def run(self, prompt):
        self.prompts.append(prompt)
        return PROBLEM_JSON


class FakeLLM:
    model = "fake-judge"

    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, messages, **kwargs):
        content = messages[-1]["content"]
        if "Score each dimension" in content:
            return JUDGE_JSON
        if "Compare the two problems" in content:
            return COMPARE_JSON
        return ""


class TestPipelineOffline(unittest.TestCase):
    def test_full_pipeline(self):
        original_llm = mod.LLM
        mod.LLM = FakeLLM
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tool = mod.DataGenerationEvaluationTool(output_root=tmp, verbose=False)
                tool._load_references = lambda: [
                    {
                        "problem_id": "r0",
                        "problem": "Find the smallest positive integer n such that n^2 + 2 is divisible by 3.",
                        "answer": 1,
                        "solution": "",
                    },
                    {
                        "problem_id": "r1",
                        "problem": "How many positive divisors does 36 have?",
                        "answer": 9,
                        "solution": "",
                    },
                ]

                results = tool.run(
                    agent=FakeAgent(),
                    num_problems=2,
                    seed=42,
                    export_results=True,
                    generate_report=True,
                )

                self.assertEqual(results["num_problems"], 2)
                self.assertEqual(results["metrics"]["generation"]["generated"], 2)
                self.assertIsNotNone(results["metrics"]["judge"])
                self.assertIsNotNone(results["metrics"]["win_rate"])
                self.assertEqual(results["metrics"]["win_rate"]["invalid"], 0)
                self.assertIn("passed", results["quality_gate"])

                self.assertTrue(Path(results["result_path"]).exists())
                self.assertTrue(Path(results["report_path"]).exists())

                payload = json.loads(Path(results["result_path"]).read_text(encoding="utf-8"))
                self.assertEqual(payload["benchmark"], "DataGeneration")
                self.assertEqual(payload["seed"], 42)

                # 从结果 JSON 重出报告，不应再调用 LLM
                regenerated = tool.report_from_result(results["result_path"])
                self.assertTrue(regenerated.exists())
        finally:
            mod.LLM = original_llm

    def test_no_problems_returns_error(self):
        class BrokenAgent:
            name = "broken"

            def run(self, prompt):
                return "not json"

        original_llm = mod.LLM
        mod.LLM = FakeLLM
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tool = mod.DataGenerationEvaluationTool(output_root=tmp, verbose=False)
                tool._load_references = lambda: []
                results = tool.run(agent=BrokenAgent(), num_problems=1, export_results=False, generate_report=False)
                self.assertEqual(results["error"], "no_problems_generated")
        finally:
            mod.LLM = original_llm


if __name__ == "__main__":
    unittest.main()
