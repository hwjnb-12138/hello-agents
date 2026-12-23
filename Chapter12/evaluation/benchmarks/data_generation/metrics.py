"""
数据生成评估的统计工具

只依赖标准库：
- Wilson 区间：小样本比例的置信区间（胜率、通过率）
- 均值 + 正态近似 CI：评委分数的置信区间
- 汇总函数：统一成 {value, ci95, n} 的结构，避免报告里只出现一个裸数字
"""

import math
from typing import Any, Dict, List, Optional, Sequence


Z_95 = 1.96


def wilson_interval(successes: int, total: int, z: float = Z_95) -> Optional[List[float]]:
    """二项比例的 Wilson 置信区间；total=0 时返回 None。"""
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def rate(successes: int, total: int) -> Dict[str, Any]:
    """比例 + 95% Wilson CI。"""
    return {
        "numerator": successes,
        "denominator": total,
        "value": round(successes / total, 4) if total else None,
        "ci95": wilson_interval(successes, total),
    }


def mean_with_ci(values: Sequence[float], z: float = Z_95, min_n_for_ci: int = 5) -> Dict[str, Any]:
    """均值 + 95% CI（正态近似）。

    n < min_n_for_ci 时不报告 CI：小样本下正态近似会给出过窄的区间，
    对 1-5 分的评委分尤其误导，宁可不给。
    """
    clean = [float(v) for v in values if v is not None]
    n = len(clean)
    if n == 0:
        return {"value": None, "ci95": None, "std": None, "n": 0}
    mean = sum(clean) / n
    if n < max(2, min_n_for_ci):
        return {"value": round(mean, 3), "ci95": None, "std": None, "n": n}
    variance = sum((x - mean) ** 2 for x in clean) / (n - 1)
    std = math.sqrt(variance)
    margin = z * std / math.sqrt(n)
    return {
        "value": round(mean, 3),
        "ci95": [round(mean - margin, 3), round(mean + margin, 3)],
        "std": round(std, 3),
        "n": n,
    }


def summarize_scores(values: Sequence[float]) -> Dict[str, Any]:
    """评委分数汇总（1-5 分制）。"""
    return mean_with_ci(values)


def pct(value: Optional[float], digits: int = 1) -> str:
    """把 0-1 的比例格式化成百分比字符串，None -> 'n/a'。"""
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def format_ci(bounds: Optional[Sequence[float]], digits: int = 1) -> str:
    """把 CI 格式化成 [a%, b%]；None -> 'n/a'。"""
    if not bounds:
        return "n/a"
    return f"[{bounds[0] * 100:.{digits}f}%, {bounds[1] * 100:.{digits}f}%]"
