"""
数据生成质量评估入口

流程：
    SimpleAgent 生成 AIME 题 -> 程序化校验 -> LLM Judge -> 对真题胜率 -> 报告

运行：
    .venv/bin/python TestDataGeneration.py

成本提示：
    num_problems=2 时大约 6 次 LLM 调用（2 次生成 + 2 次评委 + 2 次对比）。
    需要更稳的结论时把它调到 10-30，并给评委换一个不同家族的模型。
"""

import os

from LLM import LLM
from SimpleAgent import SimpleAgent
from evaluation.benchmarks.data_generation.data_generation_evaluation_tool import (
    DataGenerationEvaluationTool,
)
from evaluation.benchmarks.data_generation.generation import GENERATOR_SYSTEM_PROMPT


def main() -> None:
    num_problems = int(os.getenv("DATAGEN_NUM_PROBLEMS", "2"))

    # 1. 被测智能体：负责生成题目
    llm = LLM()
    agent = SimpleAgent(
        name="test-DataGen",
        llm=llm,
        system_prompt=GENERATOR_SYSTEM_PROMPT,
    )

    # 2. 一键评估
    tool = DataGenerationEvaluationTool(aime_year=2025, verbose=True)
    results = tool.run(
        agent=agent,
        num_problems=num_problems,
        seed=42,
        generate=True,
        export_results=True,
        generate_report=True,
    )

    # 3. 打印关键指标
    if results.get("error"):
        print(f"\n❌ 评估未完成: {results['error']}")
        return

    v = results["metrics"]["validation"]
    print(f"\n有效题目: {v['num_valid']}/{v['num_problems']}")
    print(f"重复率: {v['duplicate_rate']:.2%}  泄漏率: {v.get('leak_rate', 0):.2%}")

    judge = results["metrics"].get("judge")
    if judge:
        print(f"评委均分: {judge['average_total_score']}（失败 {judge['num_failed']}）")

    win = results["metrics"].get("win_rate")
    if win:
        print(f"胜率(不含平局): {win['win_rate_excl_ties']:.2%}  CI: {win['win_rate_excl_ties_ci95']}")

    print(f"质量门禁: {'通过' if results['quality_gate']['passed'] else '未通过'}")
    print(f"报告: {results.get('report_path')}")


if __name__ == "__main__":
    main()
