"""
data_generation 的离线单测（不访问网络 / 不调用真实 LLM）

运行：
    .venv/bin/python -m unittest discover -s tests -v

覆盖的是这次修复的几类「静默错误」：
- 评委失败不再折算成 3.0 分
- 分数越界被 clamp
- 胜率采样可复现、参考题无放回、Invalid 不等同于 Tie
- 生成响应解析容忍围栏 / LaTeX 未转义 / 前后废话
- 程序化校验能抓出越界答案、缺解答、重复、抄真题
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.benchmarks.data_generation.generation import (
    GenerationParseError,
    parse_generation_response,
)
from evaluation.benchmarks.data_generation.llm_judge import LLMJudgeEvaluator
from evaluation.benchmarks.data_generation.win_rate import WinRateEvaluator
from evaluation.benchmarks.data_generation.validation import check_problem, validate_set
from evaluation.benchmarks.data_generation.dataset import AIDataset
from evaluation.benchmarks.data_generation.metrics import mean_with_ci, wilson_interval


class StubLLM:
    """可编程的 LLM 桩：按顺序返回给定回复。"""

    def __init__(self, replies=None, model="stub-judge"):
        self.replies = list(replies or [])
        self.model = model
        self.calls = []
        self._idx = 0

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if not self.replies:
            return ""
        reply = self.replies[min(self._idx, len(self.replies) - 1)]
        self._idx += 1
        return reply


GOOD_SCORES = '{"correctness": 4, "clarity": 4, "difficulty_match": 4, "completeness": 4}'


class TestGenerationParsing(unittest.TestCase):
    def test_fenced_json_with_latex(self):
        raw = (
            "Here you go:\n" + "```json\n"
            + '{"problem": "Find $\\frac{1}{2}+1$.", "answer": 3, "solution": "Compute $\\frac{1}{2}+1$."}\n'
            + "```"
        )
        parsed = parse_generation_response(raw)
        self.assertEqual(parsed["answer"], 3)
        self.assertIn("problem", parsed)

    def test_object_embedded_in_prose(self):
        raw = 'Sure. {"problem": "What is 2+2?", "answer": "4", "solution": "Add them."} Done.'
        parsed = parse_generation_response(raw)
        self.assertEqual(parsed["answer"], 4)

    def test_array_wrapped(self):
        raw = '[{"problem": "Q?", "answer": 7, "solution": "S"}]'
        self.assertEqual(parse_generation_response(raw)["answer"], 7)

    def test_empty_raises(self):
        with self.assertRaises(GenerationParseError):
            parse_generation_response("")

    def test_missing_solution_raises(self):
        with self.assertRaises(GenerationParseError):
            parse_generation_response('{"problem": "Q?", "answer": 1}')


class TestJudge(unittest.TestCase):
    def test_empty_response_is_failure_not_three(self):
        judge = LLMJudgeEvaluator(llm=StubLLM([""]), max_retries=0, verbose=False)
        result = judge.evaluate_single({"problem_id": "p", "problem": "q", "answer": 1, "solution": "s"})
        self.assertTrue(result["failed"])
        self.assertIsNone(result["scores"])
        self.assertIsNone(result["total_score"])
        self.assertEqual(result["error"], "empty_response")

    def test_out_of_range_clamped(self):
        reply = '{"correctness": 99, "clarity": -5, "difficulty_match": 7, "completeness": 4}'
        judge = LLMJudgeEvaluator(llm=StubLLM([reply]), max_retries=0, verbose=False)
        result = judge.evaluate_single({"problem_id": "p", "problem": "q", "answer": 1, "solution": "s"})
        self.assertFalse(result["failed"])
        self.assertEqual(result["scores"]["correctness"], 5.0)
        self.assertEqual(result["scores"]["clarity"], 1.0)
        self.assertLessEqual(result["total_score"], 5.0)

    def test_missing_dimension_is_failure(self):
        judge = LLMJudgeEvaluator(llm=StubLLM(['{"correctness": 4}']), max_retries=1, verbose=False)
        result = judge.evaluate_single({"problem_id": "p", "problem": "q", "answer": 1, "solution": "s"})
        self.assertTrue(result["failed"])
        self.assertIn("missing_dimension", result["error"])

    def test_failures_excluded_from_metrics(self):
        stub = StubLLM([GOOD_SCORES, "", GOOD_SCORES, ""])
        judge = LLMJudgeEvaluator(llm=stub, max_retries=0, verbose=False)
        batch = judge.evaluate_batch(
            [{"problem_id": f"p{i}", "problem": "q", "answer": 1, "solution": "s"} for i in range(4)]
        )
        metrics = batch["metrics"]
        self.assertEqual(metrics["num_scored"], 2)
        self.assertEqual(metrics["num_failed"], 2)
        self.assertEqual(metrics["failure_rate"], 0.5)
        self.assertEqual(metrics["average_total_score"], 4.0)
        self.assertEqual(metrics["pass_rate"], 1.0)

    def test_temperature_is_passed(self):
        stub = StubLLM([GOOD_SCORES])
        judge = LLMJudgeEvaluator(llm=stub, max_retries=0, verbose=False)
        judge.evaluate_single({"problem_id": "p", "problem": "q", "answer": 1, "solution": "s"})
        _, kwargs = stub.calls[0]
        self.assertEqual(kwargs.get("temperature"), 0.0)


class TestWinRate(unittest.TestCase):
    def _gen(self, n=5):
        return [
            {"problem_id": f"g{i}", "problem": f"Generate problem number {i}", "answer": 1, "solution": "s"}
            for i in range(n)
        ]

    def _ref(self, n=6):
        return [
            {"problem_id": f"r{i}", "problem": f"Reference problem number {i}", "answer": 1, "solution": ""}
            for i in range(n)
        ]

    def test_same_seed_same_pairs(self):
        stub = StubLLM(['{"winner": "Tie", "reason": "same"}'])
        a = WinRateEvaluator(llm=stub, verbose=False).evaluate_win_rate(self._gen(), self._ref(), seed=7)
        b = WinRateEvaluator(llm=stub, verbose=False).evaluate_win_rate(self._gen(), self._ref(), seed=7)
        self.assertEqual(
            [c["gen_problem_id"] for c in a["comparisons"]],
            [c["gen_problem_id"] for c in b["comparisons"]],
        )

    def test_references_without_replacement(self):
        stub = StubLLM(['{"winner": "Tie", "reason": "same"}'])
        result = WinRateEvaluator(llm=stub, verbose=False).evaluate_win_rate(
            self._gen(4), self._ref(6), seed=1
        )
        refs = [c["ref_problem_id"] for c in result["comparisons"]]
        self.assertEqual(len(refs), len(set(refs)))

    def test_invalid_is_not_tie(self):
        stub = StubLLM(["I cannot decide."])
        result = WinRateEvaluator(llm=stub, verbose=False).evaluate_win_rate(
            self._gen(3), self._ref(3), seed=0
        )
        metrics = result["metrics"]
        self.assertEqual(metrics["ties"], 0)
        self.assertEqual(metrics["invalid"], 3)
        self.assertEqual(metrics["invalid_rate"], 1.0)
        self.assertIsNone(metrics["win_rate"])

    def test_ties_excluded_from_excl_ties(self):
        stub = StubLLM(['{"winner": "Problem A", "reason": "better"}'])
        result = WinRateEvaluator(llm=stub, verbose=False).evaluate_win_rate(
            self._gen(4), self._ref(4), seed=3
        )
        metrics = result["metrics"]
        self.assertEqual(metrics["invalid"], 0)
        self.assertIsNotNone(metrics["win_rate_excl_ties"])
        self.assertEqual(metrics["win_rate_excl_ties"], 0.5)

    def test_empty_references_raise(self):
        with self.assertRaises(ValueError):
            WinRateEvaluator(llm=StubLLM(["x"]), verbose=False).evaluate_win_rate(self._gen(2), [], seed=0)

    def test_num_comparisons_out_of_range(self):
        with self.assertRaises(ValueError):
            WinRateEvaluator(llm=StubLLM(["x"]), verbose=False).evaluate_win_rate(
                self._gen(2), self._ref(5), num_comparisons=9, seed=0
            )


class TestValidation(unittest.TestCase):
    def _problem(self, **overrides):
        base = {
            "problem_id": "g0",
            "problem": "Let n be a positive integer such that n squared plus one is divisible by 5. Find the smallest n.",
            "answer": 2,
            "solution": "Testing small values gives n=2 because 2^2+1=5, which is divisible by 5. Hence the answer is 2.",
        }
        base.update(overrides)
        return base

    def test_valid_problem(self):
        result = check_problem(self._problem())
        self.assertTrue(result["valid"])
        self.assertEqual(result["errors"], [])

    def test_answer_out_of_range(self):
        result = check_problem(self._problem(answer=1234))
        self.assertIn("answer_out_of_range", result["errors"])
        self.assertFalse(result["valid"])

    def test_missing_solution(self):
        result = check_problem(self._problem(solution=""))
        self.assertIn("missing_solution", result["errors"])

    def test_near_duplicate(self):
        first = self._problem(problem_id="g0")
        second = self._problem(problem_id="g1")
        result = check_problem(second, previous=[first])
        self.assertIn("near_duplicate", result["warnings"])

    def test_copied_from_reference(self):
        ref = {"problem_id": "r0", "problem": self._problem()["problem"], "answer": 2}
        result = check_problem(self._problem(), references=[ref])
        self.assertIn("copied_from_reference", result["warnings"])

    def test_set_summary_rates(self):
        problems = [
            self._problem(problem_id="g0"),
            self._problem(problem_id="g1", answer=1000),
        ]
        summary = validate_set(problems)["summary"]
        self.assertEqual(summary["num_problems"], 2)
        self.assertEqual(summary["num_valid"], 1)
        self.assertEqual(summary["valid_rate"], 0.5)
        self.assertIn("answer_out_of_range", summary["error_counts"])

    def test_unbalanced_latex_warning(self):
        result = check_problem(
            self._problem(problem="Find $x$ if $x+1=2 and x is positive, then compute the value of x.")
        )
        self.assertIn("unbalanced_latex", result["warnings"])


class TestDataset(unittest.TestCase):
    def test_load_generated_envelope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generated.json"
            path.write_text(
                json.dumps({"metadata": {"n": 1}, "problems": [{"problem": "Q?", "answer": 5, "solution": "S"}]}),
                encoding="utf-8",
            )
            problems = AIDataset(dataset_type="generated", data_path=str(path)).load()
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0]["answer"], 5)

    def test_unsupported_year_raises(self):
        with self.assertRaises(ValueError):
            AIDataset(dataset_type="real", year=1999).load()


class TestMetrics(unittest.TestCase):
    def test_wilson_bounds(self):
        low, high = wilson_interval(5, 10)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_wilson_zero_total(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_mean_ci_hidden_for_small_n(self):
        # n=2 时不报告 CI，避免正态近似给出过窄区间
        self.assertIsNone(mean_with_ci([4.0, 5.0])["ci95"])
        self.assertIsNotNone(mean_with_ci([4.0] * 5)["ci95"])


if __name__ == "__main__":
    unittest.main()
