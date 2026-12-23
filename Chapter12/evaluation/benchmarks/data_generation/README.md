# Data Generation 评估

评估「Agent 生成 AIME 风格题目」的质量。与 BFCL（工具调用）、GAIA（通用助手）并列，
但这里被评估的对象是 **Agent 产出的数据**，而不是 Agent 在某个任务上的答案。

## 快速开始

    cd /Users/hewenjie/Desktop/Agent-evaluation

    # 端到端跑一遍（默认 2 题，约 6 次 LLM 调用）
    .venv/bin/python TestDataGeneration.py

    # 想要更稳的结论
    DATAGEN_NUM_PROBLEMS=10 .venv/bin/python TestDataGeneration.py

    # 只跑离线单测
    .venv/bin/python -m unittest discover -s tests -v

也可以直接调工具：

    from LLM import LLM
    from SimpleAgent import SimpleAgent
    from evaluation import DataGenerationEvaluationTool
    from evaluation.benchmarks.data_generation.generation import GENERATOR_SYSTEM_PROMPT

    agent = SimpleAgent(name="generator", llm=LLM(), system_prompt=GENERATOR_SYSTEM_PROMPT)
    results = DataGenerationEvaluationTool().run(agent, num_problems=10, seed=42)
    print(results["metrics"]["win_rate"]["win_rate_excl_ties"])

## 流程

    AIME 2025 真题（30 道）
            │  作为风格/难度参考（seed）
            ▼
    ProblemGenerator ── agent.run() ── 容错 JSON 解析（失败重试）
            │
            ├─► validation.py   程序化校验：0-999、LaTeX、重复、泄漏、分布
            ├─► llm_judge.py    四维打分（temperature=0，失败单独计数）
            └─► win_rate.py     对真题成对比较（固定种子、无放回、位置交替）
                    │
                    ▼
    evaluation_results/data_generation/*.json
    evaluation_reports/data_generation_report_*.md

## 指标

| 指标 | 含义 | 归属 |
|---|---|---|
| valid_rate | 通过程序化校验的比例 | validation |
| duplicate_rate | 生成集内部 5-gram Jaccard >= 0.8 的比例 | validation |
| leak_rate | 与任意 AIME 真题 Jaccard >= 0.6 的比例（抄写/洗稿） | validation |
| answer_range_tv_distance | 答案 0-999 分 10 桶，与真题分布的 TV 距离 | validation |
| average_total_score | 四维均分（1-5），只统计成功评分的题 | judge |
| failure_rate | 评委失败比例（空响应 / 非法 JSON / 缺维度） | judge |
| win_rate_excl_ties | 生成胜 /（生成胜 + 生成负），附 Wilson 95% CI | win_rate |
| tie_rate / invalid_rate | 平局率 / 无效对比率（解析失败单独计） | win_rate |
| position_effect | 生成题在 A 位与 B 位的胜率差（每侧 >=5 次才可解读） | win_rate |

## 质量门禁

默认阈值（可在 DataGenerationEvaluationTool 实例上覆盖）：

- valid_rate >= 0.8
- duplicate_rate <= 0.1
- leak_rate <= 0.1
- judge_failure_rate <= 0.05
- judge_average >= 3.5
- invalid_comparison_rate <= 0.1
- win_rate_ci_lower >= 0.4

任何一项不通过，quality_gate.passed = False，报告里会列出未通过项。
**n 很小时通常卡在最后一项**——这是有意的，样本量不足就不该宣称「不劣于真题」。

## 复现性

- seed 固定：参考题采样、胜率配对、评委抽样；
- 评委 temperature=0；
- 生成阶段仍有模型随机性，且未固定模型快照，因此「同 seed 完全复现」只覆盖评估阶段；
- AIDataset 支持 revision= 固定 HuggingFace commit。

## 局限性

1. 数学正确性仍依赖 LLM Judge；没有 CAS / 形式化验证。可扩展：用 SymPy 复算整数答案。
2. 泄漏检查是 n-gram 级别，抓不到语义等价的重述。
3. 评委与生成器可能同族（默认都是 deepseek-flash），存在自偏好；建议 judge_model 换成其他家族。
4. 参考集只有 AIME 2025 的 30 道题，胜率 CI 很宽。
5. difficulty_match 本质是集合属性，逐题打分只是近似。

## 与旧实现的差异

旧版两个 evaluator 会**静默产出错误结论**，这次做了硬性修改：

| 旧行为 | 新行为 |
|---|---|
| 解析失败 → 3.0 分 | failed=True，scores=None，不进入统计 |
| 分数不校验 | clamp 到 [1,5]，缺维度视为失败 |
| 无 temperature | 显式 temperature=0 |
| 胜率无种子、参考题有放回 | Random(seed)、按 epoch 无放回、位置交替 |
| 解析失败 → Tie | Invalid，单独计数并排除 |
| 模板 JSON 带 // 注释 | 删除注释，winner 取值在正文中说明 |
| 空参考集 → 0% | 显式 ValueError |
| year 被忽略 | 年份映射仓库，未知年份报错 |
| 顶层 import huggingface_hub | 函数内 lazy import，缓存放到 data/aime |
