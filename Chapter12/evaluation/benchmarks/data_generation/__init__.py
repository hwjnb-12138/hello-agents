"""
Data Generation Evaluation Module

评估「Agent 生成数据」的质量：
- Generation: 用被测 Agent 生成 AIME 风格题目
- Validation: 程序化校验（结构 / 答案范围 / 重复 / 泄漏 / 分布）
- LLM Judge: 四维打分（失败单独计数）
- Win Rate: 对 AIME 真题的成对胜率（固定种子 + 置信区间）
"""

from .dataset import AIDataset
from .generation import (
    GenerationParseError,
    ProblemGenerator,
    parse_generation_response,
    save_generated,
)
from .validation import check_problem, validate_set
from .llm_judge import JudgeParseError, LLMJudgeEvaluator
from .win_rate import WinRateEvaluator
from .metrics import mean_with_ci, rate, wilson_interval
from .data_generation_evaluation_tool import DataGenerationEvaluationTool

__all__ = [
    # 数据
    "AIDataset",
    # 生成
    "ProblemGenerator",
    "GenerationParseError",
    "parse_generation_response",
    "save_generated",
    # 校验
    "check_problem",
    "validate_set",
    # 评估
    "LLMJudgeEvaluator",
    "JudgeParseError",
    "WinRateEvaluator",
    "DataGenerationEvaluationTool",
    # 统计
    "rate",
    "mean_with_ci",
    "wilson_interval",
]
