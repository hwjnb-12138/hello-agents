"""
HelloAgents 智能体评估模块

本模块提供了完整的智能体评估框架,包括:
- BFCL (Berkeley Function Calling Leaderboard): 工具调用能力评估
- GAIA (General AI Assistants): 通用AI助手能力评估
- Data Generation: Agent 生成数据的质量评估（LLM Judge + Win Rate）

主要组件:
- benchmarks: 各种评估基准测试
  - bfcl: BFCL评估（包含专用metrics）
  - gaia: GAIA评估（包含专用metrics）
  - data_generation: 生成质量评估（生成 / 校验 / 评委 / 胜率）

使用示例:
    >>> from evaluation import DataGenerationEvaluationTool
    >>> from LLM import LLM
    >>> from SimpleAgent import SimpleAgent
    >>>
    >>> agent = SimpleAgent(name="Generator", llm=LLM())
    >>> tool = DataGenerationEvaluationTool()
    >>> results = tool.run(agent, num_problems=5)
    >>> print(results["metrics"]["win_rate"]["win_rate_excl_ties"])
"""

# 导出benchmark评估器和数据集
from .benchmarks.bfcl.dataset import BFCLDataset
from .benchmarks.bfcl.evaluator import BFCLEvaluator
from .benchmarks.gaia.dataset import GAIADataset
from .benchmarks.gaia.evaluator import GAIAEvaluator
from .benchmarks.data_generation.dataset import AIDataset
from .benchmarks.data_generation.generation import ProblemGenerator
from .benchmarks.data_generation.validation import check_problem, validate_set
from .benchmarks.data_generation.llm_judge import LLMJudgeEvaluator
from .benchmarks.data_generation.win_rate import WinRateEvaluator
from .benchmarks.data_generation.data_generation_evaluation_tool import DataGenerationEvaluationTool

__version__ = "0.1.0"

__all__ = [
    # Benchmark数据集
    "BFCLDataset",
    "GAIADataset",
    "AIDataset",

    # Benchmark评估器
    "BFCLEvaluator",
    "GAIAEvaluator",
    "LLMJudgeEvaluator",
    "WinRateEvaluator",

    # 数据生成
    "ProblemGenerator",
    "check_problem",
    "validate_set",
    "DataGenerationEvaluationTool",
]
