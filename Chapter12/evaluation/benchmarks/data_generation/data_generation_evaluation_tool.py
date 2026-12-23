"""
数据生成质量评估工具

把「现有 data_generation 三个模块」串成一条可运行的链路：

    被测 Agent --生成--> 题目 JSON
                          |
                          +--> 程序化校验（格式/答案/重复/泄漏/分布）
                          +--> LLM Judge（四维打分，失败单独计数）
                          +--> Win Rate（对 AIME 真题，固定种子 + 置信区间）
                          |
                          +--> evaluation_results/data_generation/*.json
                          +--> evaluation_reports/data_generation_report_*.md

用法与 BFCLEvaluationTool / GAIAEvaluationTool 保持一致：tool.run(agent, ...)
"""

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from Tool import Tool, ToolParameter
from LLM import LLM

from .dataset import AIDataset
from .generation import ProblemGenerator, save_generated
from .validation import validate_set
from .llm_judge import LLMJudgeEvaluator
from .win_rate import WinRateEvaluator
from .metrics import format_ci, pct


class DataGenerationEvaluationTool(Tool):
    """评估「Agent 生成 AIME 风格题目」的质量。"""

    # 质量门禁阈值（可在实例上覆盖）
    MIN_VALID_RATE = 0.8
    MAX_DUPLICATE_RATE = 0.1
    MAX_LEAK_RATE = 0.1
    MAX_JUDGE_FAILURE_RATE = 0.05
    MAX_INVALID_COMPARISON_RATE = 0.1
    MIN_JUDGE_AVERAGE = 3.5
    MIN_WIN_RATE_CI_LOWER = 0.4

    def __init__(
        self,
        aime_year: int = 2025,
        cache_dir: Optional[str] = None,
        output_root: Optional[str] = None,
        verbose: bool = True,
    ):
        super().__init__(
            name="data_generation_evaluation",
            description=(
                "评估 Agent 生成 AIME 风格题目的质量：程序化校验 + LLM Judge + 对真题胜率，"
                "输出 JSON 结果与 Markdown 报告。"
            ),
        )
        self.aime_year = aime_year
        self.cache_dir = cache_dir
        self.output_root = Path(output_root) if output_root else Path.cwd()
        self.verbose = verbose

    # ------------------------------------------------------------- contract

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(name="agent", type="object", description="要评估的生成智能体", required=True),
            ToolParameter(name="num_problems", type="integer", description="生成题目数量", required=False, default=5),
            ToolParameter(name="judge_model", type="string", description="评委模型名，默认沿用项目默认模型", required=False, default=None),
            ToolParameter(name="num_comparisons", type="integer", description="胜率对比次数，默认 min(有效题数, 真题数)", required=False, default=None),
            ToolParameter(name="seed", type="integer", description="随机种子（生成参考题、胜率采样共用）", required=False, default=42),
            ToolParameter(name="generate", type="boolean", description="True 表示现场生成；False 表示从 generated_path 读取", required=False, default=True),
            ToolParameter(name="generated_path", type="string", description="已生成数据的 JSON 路径（generate=False 时使用）", required=False, default=None),
        ]

    # ------------------------------------------------------------------ run

    def run(
        self,
        agent: Any = None,
        num_problems: int = 5,
        judge_model: Optional[str] = None,
        num_comparisons: Optional[int] = None,
        seed: int = 42,
        generate: bool = True,
        generated_path: Optional[str] = None,
        max_judge_samples: Optional[int] = None,
        include_solutions: bool = False,
        export_results: bool = True,
        generate_report: bool = True,
    ) -> Dict[str, Any]:
        """一键运行：生成（或加载）→ 校验 → 评委 → 胜率 → 导出。"""
        started = datetime.now()
        timestamp = started.strftime("%Y%m%d_%H%M%S")
        errors: List[str] = []
        rng = random.Random(seed)

        if self.verbose:
            print("\n" + "=" * 64)
            print("数据生成质量评估")
            print("=" * 64)
            print(f"   智能体: {getattr(agent, 'name', 'Unknown')}")
            print(f"   题目数量: {num_problems}")
            print(f"   AIME 年份: {self.aime_year}")
            print(f"   随机种子: {seed}")

        # 1) 参考数据（失败则降级：仍做校验与评委，跳过泄漏/胜率）
        references: List[Dict[str, Any]] = []
        try:
            references = self._load_references()
        except Exception as e:
            errors.append(f"reference_load_failed: {type(e).__name__}: {e}")
            if self.verbose:
                print(f"   ⚠️ 参考数据加载失败，将跳过胜率与泄漏检查: {e}")

        # 2) 生成或加载
        generation: Dict[str, Any] = {}
        if generate:
            if agent is None:
                raise ValueError("generate=True 时必须传入 agent")
            generation = self._generate(agent, references, num_problems, rng)
            problems = generation["problems"]
        else:
            if not generated_path:
                raise ValueError("generate=False 时必须提供 generated_path")
            problems = AIDataset(dataset_type="generated", data_path=generated_path).load()
            generation = {
                "requested": len(problems),
                "generated": len(problems),
                "problems": problems,
                "records": [],
                "elapsed": 0.0,
                "source": generated_path,
            }

        if not problems:
            return {
                "benchmark": "DataGeneration",
                "agent_name": getattr(agent, "name", "Unknown"),
                "error": "no_problems_generated",
                "errors": errors,
                "generation": {k: v for k, v in generation.items() if k != "problems"},
            }

        # 3) 程序化校验
        validation = validate_set(problems, references=references)
        valid_ids = set(validation["summary"]["valid_ids"])
        valid_problems = [p for p in problems if p.get("problem_id") in valid_ids]
        if self.verbose:
            print(
                f"\n🔍 校验完成: {len(valid_problems)}/{len(problems)} 有效，"
                f"重复率 {pct(validation['summary']['duplicate_rate'])}，"
                f"泄漏率 {pct(validation['summary']['leak_rate'])}"
            )

        # 4) LLM Judge
        judge_llm = LLM(model=judge_model) if judge_model else LLM()
        judge_results: Optional[Dict[str, Any]] = None
        if valid_problems:
            judge_problems = valid_problems
            if max_judge_samples and max_judge_samples < len(judge_problems):
                idx = rng.sample(range(len(judge_problems)), max_judge_samples)
                judge_problems = [judge_problems[i] for i in sorted(idx)]
            ref_by_id = {r["problem_id"]: r for r in references}
            judge_refs = [ref_by_id.get(p.get("seed_id")) for p in judge_problems]
            judge_results = LLMJudgeEvaluator(llm=judge_llm, verbose=self.verbose).evaluate_batch(
                judge_problems, references=judge_refs
            )
        else:
            errors.append("no_valid_problems_for_judge")

        # 5) Win Rate
        win_rate_results: Optional[Dict[str, Any]] = None
        if valid_problems and references:
            try:
                win_rate_results = WinRateEvaluator(llm=judge_llm, verbose=self.verbose).evaluate_win_rate(
                    valid_problems,
                    references,
                    num_comparisons=num_comparisons,
                    seed=seed,
                    include_solutions=include_solutions,
                )
            except Exception as e:
                errors.append(f"win_rate_failed: {type(e).__name__}: {e}")
                if self.verbose:
                    print(f"   ⚠️ 胜率评估失败: {e}")
        else:
            errors.append("win_rate_skipped: 缺少有效题目或参考数据")

        # 6) 汇总
        metrics = {
            "generation": {
                "requested": generation.get("requested"),
                "generated": generation.get("generated"),
                "success_rate": round(generation["generated"] / generation["requested"], 4)
                if generation.get("requested") else None,
                "elapsed_seconds": generation.get("elapsed"),
            },
            "validation": validation["summary"],
            "judge": judge_results["metrics"] if judge_results else None,
            "win_rate": win_rate_results["metrics"] if win_rate_results else None,
        }
        gate = self._quality_gate(metrics)

        results: Dict[str, Any] = {
            "benchmark": "DataGeneration",
            "agent_name": getattr(agent, "name", "Unknown"),
            "judge_model": (judge_results or {}).get("judge_model") or getattr(judge_llm, "model", None),
            "aime_year": self.aime_year,
            "seed": seed,
            "include_solutions": include_solutions,
            "timestamp": started.isoformat(timespec="seconds"),
            "generated_path": str(generation.get("source") or ""),
            "num_problems": len(problems),
            "problems": problems,
            "generation": {k: v for k, v in generation.items() if k != "problems"},
            "validation": validation,
            "judge": judge_results,
            "win_rate": win_rate_results,
            "metrics": metrics,
            "quality_gate": gate,
            "errors": errors,
        }

        # 7) 导出
        if export_results:
            results["result_path"] = str(self._export(results, timestamp))
        if generate_report:
            results["report_path"] = str(self._report(results, timestamp))

        if self.verbose:
            self._print_summary(results)

        return results

    # ------------------------------------------------------------- pipeline

    def _load_references(self) -> List[Dict[str, Any]]:
        dataset = AIDataset(
            dataset_type="real",
            year=self.aime_year,
            cache_dir=self.cache_dir,
        )
        return dataset.load()

    def _generate(
        self,
        agent: Any,
        references: List[Dict[str, Any]],
        num_problems: int,
        rng: random.Random,
    ) -> Dict[str, Any]:
        # 参考题打乱后循环取，保证 seed 与题目一一对应且可复现
        pool = list(references)
        rng.shuffle(pool)
        seeds = []
        if pool:
            while len(seeds) < num_problems:
                seeds.extend(pool)
            seeds = seeds[:num_problems]

        generator = ProblemGenerator(agent, verbose=self.verbose)
        generation = generator.generate(seeds=seeds, num_problems=num_problems)

        path = (
            self.output_root
            / "evaluation_results"
            / "data_generation"
            / f"generated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        if generation["problems"]:
            save_generated(
                generation["problems"],
                str(path),
                metadata={
                    "agent": getattr(agent, "name", "unknown"),
                    "requested": generation["requested"],
                    "generated": generation["generated"],
                    "aime_year": self.aime_year,
                },
            )
            generation["source"] = str(path)
        return generation

    # ---------------------------------------------------------------- gate

    def _quality_gate(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = []

        def add(name: str, value: Any, passed: bool) -> None:
            checks.append({"name": name, "value": value, "passed": bool(passed)})

        validation = metrics["validation"]
        add(
            f"valid_rate >= {self.MIN_VALID_RATE}",
            validation["valid_rate"],
            validation["valid_rate"] >= self.MIN_VALID_RATE,
        )
        add(
            f"duplicate_rate <= {self.MAX_DUPLICATE_RATE}",
            validation["duplicate_rate"],
            validation["duplicate_rate"] <= self.MAX_DUPLICATE_RATE,
        )
        if "leak_rate" in validation:
            add(
                f"leak_rate <= {self.MAX_LEAK_RATE}",
                validation["leak_rate"],
                validation["leak_rate"] <= self.MAX_LEAK_RATE,
            )

        judge = metrics.get("judge")
        if judge:
            add(
                f"judge_failure_rate <= {self.MAX_JUDGE_FAILURE_RATE}",
                judge["failure_rate"],
                judge["failure_rate"] <= self.MAX_JUDGE_FAILURE_RATE,
            )
            add(
                f"judge_average >= {self.MIN_JUDGE_AVERAGE}",
                judge["average_total_score"],
                (judge["average_total_score"] or 0) >= self.MIN_JUDGE_AVERAGE,
            )

        win_rate = metrics.get("win_rate")
        if win_rate:
            add(
                f"invalid_comparison_rate <= {self.MAX_INVALID_COMPARISON_RATE}",
                win_rate["invalid_rate"],
                (win_rate["invalid_rate"] or 0) <= self.MAX_INVALID_COMPARISON_RATE,
            )
            lower = (win_rate.get("win_rate_excl_ties_ci95") or [0, 0])[0]
            add(
                f"win_rate_ci_lower >= {self.MIN_WIN_RATE_CI_LOWER}",
                lower,
                lower >= self.MIN_WIN_RATE_CI_LOWER,
            )

        passed = all(c["passed"] for c in checks)
        return {
            "passed": passed,
            "checks": checks,
            "failed_checks": [c["name"] for c in checks if not c["passed"]],
        }

    # -------------------------------------------------------------- outputs

    def _export(self, results: Dict[str, Any], timestamp: str) -> Path:
        output_dir = self.output_root / "evaluation_results" / "data_generation"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"datagen_result_{timestamp}.json"
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.verbose:
            print(f"\n✅ 结果已保存: {path}")
        return path

    def _report(self, results: Dict[str, Any], timestamp: str) -> Path:
        m = results["metrics"]
        v = m["validation"]
        judge = m.get("judge")
        win = m.get("win_rate")
        gate = results["quality_gate"]
        lines: List[str] = []

        lines.append("# 数据生成质量评估报告")
        lines.append("")
        lines.append(f"**评估开始时间**: {results['timestamp']}")
        lines.append(f"**被测智能体**: {results['agent_name']}")
        lines.append(f"**评委模型**: {results['judge_model']}")
        lines.append(f"**参考数据**: AIME {results['aime_year']}（{v.get('num_references', 0)} 题）")
        lines.append(f"**随机种子**: {results['seed']}")
        lines.append("")
        lines.append("## 一、总览")
        lines.append("")
        lines.append("| 指标 | 数值 |")
        lines.append("|---|---|")
        lines.append(f"| 请求 / 成功生成 | {m['generation']['requested']} / {m['generation']['generated']} |")
        lines.append(f"| 有效题目 | {v['num_valid']} / {v['num_problems']}（{pct(v['valid_rate'])}） |")
        lines.append(f"| 内部重复率 | {pct(v['duplicate_rate'])} |")
        if "leak_rate" in v:
            lines.append(f"| 与真题泄漏率 | {pct(v['leak_rate'])} |")
            lines.append(f"| 答案分布 TV 距离 | {v.get('answer_range_tv_distance', 'n/a')} |")
        if judge:
            ci_bounds = judge.get("average_total_score_ci95")
            if ci_bounds:
                ci = "[" + ", ".join(f"{x:.2f}" for x in ci_bounds) + "]"
            elif judge.get("num_scored", 0) < 5:
                ci = "（n<5，不报告 CI）"
            else:
                ci = "n/a"
            lines.append(f"| 评委均分（1-5） | {judge['average_total_score']} {ci} |")
            lines.append(f"| 评委失败率 | {pct(judge['failure_rate'])} |")
        if win:
            lines.append(f"| 胜率（含平局） | {pct(win['win_rate'])} |")
            lines.append(f"| 胜率（不含平局） | {pct(win['win_rate_excl_ties'])} {format_ci(win.get('win_rate_excl_ties_ci95'))} |")
        lines.append(f"| 质量门禁 | {'✅ 通过' if gate['passed'] else '❌ 未通过'} |")
        lines.append("")
        if v["num_problems"] < 10:
            lines.append(
                f"> ⚠️ 本次只有 {v['num_problems']} 道题，置信区间极宽（或未报告），"
                "**不足以据此下结论**；请把 num_problems 提到 10-30 后重跑。"
            )
            lines.append("")

        lines.append("## 二、程序化校验")
        lines.append("")
        lines.append("| 检查项 | 计数 |")
        lines.append("|---|---|")
        if v["error_counts"]:
            for key, count in sorted(v["error_counts"].items(), key=lambda kv: -kv[1]):
                lines.append(f"| error: {key} | {count} |")
        else:
            lines.append("| error | 0 |")
        for key, count in sorted(v["warning_counts"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| warning: {key} | {count} |")
        lines.append("")
        lines.append(
            f"题面长度均值 {v['problem_chars']['mean']} 字符，"
            f"解答长度均值 {v['solution_chars']['mean']} 字符。"
        )
        lines.append("")

        lines.append("## 三、LLM Judge（1-5 分）")
        lines.append("")
        if judge:
            lines.append("| 维度 | 均分 | 95% CI |")
            lines.append("|---|---|---|")
            for dim, stats in judge["dimension_stats"].items():
                ci_bounds = stats.get("ci95")
                ci_text = f"[{ci_bounds[0]}, {ci_bounds[1]}]" if ci_bounds else "n/a"
                lines.append(f"| {dim} | {stats['value']} | {ci_text} |")
            lines.append("")
            lines.append(
                f"通过率（>=3.5）{pct(judge['pass_rate'])}，优秀率（>=4.5）{pct(judge['excellent_rate'])}，"
                f"失败 {judge['num_failed']}/{judge['num_problems']}。"
            )
        else:
            lines.append("未执行（无有效题目）。")
        lines.append("")

        lines.append("## 四、对 AIME 真题的胜率")
        lines.append("")
        if win:
            lines.append("| 指标 | 数值 |")
            lines.append("|---|---|")
            lines.append(f"| 有效对比 | {win['valid_comparisons']} |")
            lines.append(f"| 生成胜 / 负 / 平 | {win['wins']} / {win['losses']} / {win['ties']} |")
            lines.append(f"| 无效对比 | {win['invalid']}（{pct(win['invalid_rate'])}） |")
            lines.append(f"| 胜率（含平局） | {pct(win['win_rate'])} {format_ci(win.get('win_rate_ci95'))} |")
            lines.append(f"| 胜率（不含平局） | {pct(win['win_rate_excl_ties'])} {format_ci(win.get('win_rate_excl_ties_ci95'))} |")
            pos = win.get("position", {})
            first = pos.get("generated_first", {})
            second = pos.get("generated_second", {})
            reliable = win.get("position_effect_reliable")
            lines.append(
                f"| 位置效应 | A 位 {first.get('wins', 0)}/{first.get('comparisons', 0)}，"
                f"B 位 {second.get('wins', 0)}/{second.get('comparisons', 0)}，"
                f"差值 {win.get('position_effect')}"
                f"{'' if reliable else '（每侧 <5 次，仅供参考）'} |"
            )
        else:
            lines.append("未执行（缺少有效题目或参考数据）。")
        lines.append("")

        lines.append("## 五、质量门禁")
        lines.append("")
        lines.append("| 检查 | 值 | 结果 |")
        lines.append("|---|---|---|")
        for check in gate["checks"]:
            value = check["value"]
            if isinstance(value, float):
                value = f"{value:.3f}"
            lines.append(f"| {check['name']} | {value} | {'✅' if check['passed'] else '❌'} |")
        lines.append("")

        lines.append("## 六、样本（前 5 题）")
        lines.append("")
        lines.append("| ID | 题面（截断） | 答案 | 校验 | 评委均分 | 对比结果 |")
        lines.append("|---|---|---|---|---|---|")
        judge_by_id = {r["problem_id"]: r for r in (results["judge"] or {}).get("results", [])}
        win_by_id = {}
        for cmp in (results["win_rate"] or {}).get("comparisons", []):
            win_by_id.setdefault(cmp["gen_problem_id"], []).append(cmp["actual_winner"])
        valid_ids = set(v["valid_ids"])
        for problem in results["problems"][:5]:
            pid = problem["problem_id"]
            text = (problem.get("problem") or "").replace("|", "/")[:80]
            jr = judge_by_id.get(pid)
            score = "n/a" if not jr or jr.get("failed") else f"{jr['total_score']:.2f}"
            verdict = ", ".join(win_by_id.get(pid, [])) or "-"
            lines.append(
                f"| {pid} | {text} | {problem.get('answer')} | "
                f"{'✅' if pid in valid_ids else '❌'} | {score} | {verdict} |"
            )
        lines.append("")

        lines.append("## 七、如何解读")
        lines.append("")
        lines.append(
            "- **胜率是相对的**：分母是 AIME 2025 真题，不是绝对质量；"
            "真题只有 30 道，胜率的 95% CI 通常很宽。"
        )
        lines.append(
            "- **生成阶段不可完全复现**：seed 固定了参考题采样与胜率配对，"
            "但模型生成本身仍有随机性；复现结论需要固定模型版本与温度。"
        )
        lines.append(
            "- **评委不是人类**：LLM Judge 存在自偏好、长度偏好；"
            "若评委与生成器同族，胜率会偏高，需要用跨模型评委复核。"
        )
        lines.append(
            "- **程序化校验只覆盖格式**：0-999、LaTeX 配平、重复/泄漏是确定性的；"
            "数学正确性仍然依赖评委。"
        )
        lines.append(
            "- **泄漏检查是 n-gram 级别**：能抓直接抄写与轻度改写，抓不到语义等价的重述。"
        )
        lines.append("")
        if results["errors"]:
            lines.append("## 八、运行告警")
            lines.append("")
            for err in results["errors"]:
                lines.append(f"- {err}")
            lines.append("")

        output_dir = self.output_root / "evaluation_reports"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"data_generation_report_{timestamp}.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        if self.verbose:
            print(f"📄 报告已生成: {path}")
        return path

    def report_from_result(self, result_path: str) -> Path:
        """从已保存的结果 JSON 重新生成报告（不调用 LLM，便于改报告模板后复用）。"""
        data = json.loads(Path(result_path).read_text(encoding="utf-8"))
        raw_ts = data.get("timestamp") or datetime.now().isoformat(timespec="seconds")
        timestamp = raw_ts.replace("-", "").replace(":", "").replace("T", "_")[:15]
        return self._report(data, timestamp)

    def _print_summary(self, results: Dict[str, Any]) -> None:
        print("\n" + "=" * 64)
        print("🎯 最终结果")
        print("=" * 64)
        v = results["metrics"]["validation"]
        print(f"   有效题目: {v['num_valid']}/{v['num_problems']}")
        judge = results["metrics"].get("judge")
        if judge:
            print(f"   评委均分: {judge['average_total_score']}（失败 {judge['num_failed']}）")
        win = results["metrics"].get("win_rate")
        if win:
            print(f"   胜率(不含平局): {pct(win['win_rate_excl_ties'])} {format_ci(win.get('win_rate_excl_ties_ci95'))}")
        print(f"   质量门禁: {'通过' if results['quality_gate']['passed'] else '未通过'}")
        if results["quality_gate"]["failed_checks"]:
            print(f"   未通过项: {', '.join(results['quality_gate']['failed_checks'])}")
