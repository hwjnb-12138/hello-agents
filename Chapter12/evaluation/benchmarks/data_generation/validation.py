"""
题目质量校验（程序化、可复现）

LLM Judge 只能回答「读起来好不好」，这里负责回答「格式对不对、能不能解、是不是抄的」：
- 结构：problem / answer / solution 是否齐全
- 答案：是否 0-999 的整数（AIME 的硬约束）
- 格式：LaTeX 的 $ 与 {} 是否配平
- 一致性：答案是否出现在解答里（弱校验，仅告警）
- 重复：生成集内部的近重复
- 泄漏：与 AIME 真题的 n-gram 重合（记忆/洗稿）
- 分布：答案区间直方图，以及与真题的 TV 距离
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple


MIN_PROBLEM_CHARS = 40
MIN_SOLUTION_CHARS = 80

DUP_JACCARD = 0.8       # 生成集内部判重
LEAK_JACCARD = 0.6      # 与真题判为「抄」
HIGH_OVERLAP = 0.35     # 与真题「高度相似」告警

ANSWER_MIN, ANSWER_MAX = 0, 999
NGRAM_N = 5


# ------------------------------------------------------------------ helpers


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _ngrams(text: str, n: int = NGRAM_N) -> set:
    tokens = _tokens(text)
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _latex_balanced(text: str) -> bool:
    """检查 $ 成对、{} 配平、left/right 数量一致。"""
    if not text:
        return True
    dollars = len(re.findall(r"(?<!\\)\$", text))
    if dollars % 2:
        return False
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    return text.count(r"\left") == text.count(r"\right")


def _mentions_answer(solution: str, answer: int) -> bool:
    if solution is None or answer is None:
        return False
    if re.search(r"\\boxed\{\s*%d\s*\}" % answer, solution):
        return True
    return re.search(r"(?<!\d)%d(?!\d)" % answer, solution) is not None


def _histogram(values: Sequence[Any]) -> List[float]:
    """0-999 分 10 桶的比例分布。"""
    bins = [0] * 10
    for v in values:
        if isinstance(v, int) and not isinstance(v, bool) and ANSWER_MIN <= v <= ANSWER_MAX:
            bins[v // 100] += 1
    total = sum(bins)
    return [b / total for b in bins] if total else [0.0] * 10


def _tv_distance(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


# ------------------------------------------------------------------ checks


def check_problem(
    problem: Dict[str, Any],
    references: Optional[Sequence[Dict[str, Any]]] = None,
    previous: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """校验单题。errors 会阻止该题进入 judge/win-rate；warnings 只报告。"""
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    pid = problem.get("problem_id", "unknown")
    text = (problem.get("problem") or "").strip()
    solution = (problem.get("solution") or "").strip()
    answer = problem.get("answer")

    # 结构
    if not text:
        errors.append("missing_problem")
    if not solution:
        errors.append("missing_solution")
    if answer is None or (isinstance(answer, str) and not answer.strip()):
        errors.append("missing_answer")

    # 长度
    if text:
        checks["problem_chars"] = len(text)
        if len(text) < MIN_PROBLEM_CHARS:
            warnings.append("problem_too_short")
    if solution:
        checks["solution_chars"] = len(solution)
        if len(solution) < MIN_SOLUTION_CHARS:
            warnings.append("solution_too_short")

    # 答案：AIME 硬约束
    if answer is not None and not (isinstance(answer, str) and not answer.strip()):
        if isinstance(answer, bool) or not isinstance(answer, int):
            errors.append("answer_not_integer")
            checks["answer"] = answer
        else:
            checks["answer"] = answer
            if not (ANSWER_MIN <= answer <= ANSWER_MAX):
                errors.append("answer_out_of_range")

    # 格式
    if text:
        checks["latex_balanced"] = _latex_balanced(text)
        if not checks["latex_balanced"]:
            warnings.append("unbalanced_latex")

    # 答案与解答的一致性（弱校验）
    if solution and isinstance(answer, int) and not isinstance(answer, bool):
        checks["answer_in_solution"] = _mentions_answer(solution, answer)
        if not checks["answer_in_solution"]:
            warnings.append("answer_not_mentioned_in_solution")

    # 生成集内部重复
    max_dup = 0.0
    dup_of = None
    if text and previous:
        grams = _ngrams(text)
        for other in previous:
            score = jaccard(grams, _ngrams(other.get("problem", "")))
            if score > max_dup:
                max_dup, dup_of = score, other.get("problem_id")
    checks["max_duplicate_jaccard"] = round(max_dup, 3)
    checks["duplicate_of"] = dup_of
    if max_dup >= DUP_JACCARD:
        warnings.append("near_duplicate")

    # 与真题的泄漏
    max_ref = 0.0
    ref_of = None
    if text and references:
        grams = _ngrams(text)
        for ref in references:
            score = jaccard(grams, _ngrams(ref.get("problem", "")))
            if score > max_ref:
                max_ref, ref_of = score, ref.get("problem_id")
    checks["max_reference_jaccard"] = round(max_ref, 3)
    checks["most_similar_reference"] = ref_of
    if max_ref >= LEAK_JACCARD:
        warnings.append("copied_from_reference")
    elif max_ref >= HIGH_OVERLAP:
        warnings.append("high_overlap_with_reference")

    return {
        "problem_id": pid,
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


def validate_set(
    problems: Sequence[Dict[str, Any]],
    references: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """校验整个生成集，返回逐题结果 + 集合级统计。"""
    per_problem: List[Dict[str, Any]] = []
    for idx, problem in enumerate(problems):
        per_problem.append(check_problem(problem, references=references, previous=problems[:idx]))

    num = len(per_problem)
    valid_ids = [r["problem_id"] for r in per_problem if r["valid"]]
    error_counter = Counter(e for r in per_problem for e in r["errors"])
    warning_counter = Counter(w for r in per_problem for w in r["warnings"])

    duplicate_count = sum(1 for r in per_problem if r["checks"].get("max_duplicate_jaccard", 0) >= DUP_JACCARD)
    leak_count = sum(1 for r in per_problem if r["checks"].get("max_reference_jaccard", 0) >= LEAK_JACCARD)
    overlap_count = sum(1 for r in per_problem if r["checks"].get("max_reference_jaccard", 0) >= HIGH_OVERLAP)

    answers = [r["checks"].get("answer") for r in per_problem]
    problem_chars = [r["checks"].get("problem_chars", 0) for r in per_problem]
    solution_chars = [r["checks"].get("solution_chars", 0) for r in per_problem]

    summary: Dict[str, Any] = {
        "num_problems": num,
        "num_valid": len(valid_ids),
        "valid_rate": (len(valid_ids) / num) if num else 0.0,
        "valid_ids": valid_ids,
        "error_counts": dict(error_counter),
        "warning_counts": dict(warning_counter),
        "duplicate_rate": (duplicate_count / num) if num else 0.0,
        "reference_overlap_rate": (overlap_count / num) if num else 0.0,
        "leak_rate": (leak_count / num) if num else 0.0,
        "answer_range_histogram": _histogram(answers),
        "problem_chars": {
            "mean": round(sum(problem_chars) / num, 1) if num else 0,
            "min": min(problem_chars) if problem_chars else 0,
            "max": max(problem_chars) if problem_chars else 0,
        },
        "solution_chars": {
            "mean": round(sum(solution_chars) / num, 1) if num else 0,
            "min": min(solution_chars) if solution_chars else 0,
            "max": max(solution_chars) if solution_chars else 0,
        },
    }

    if references:
        ref_hist = _histogram([r.get("answer") for r in references])
        summary["reference_answer_range_histogram"] = ref_hist
        summary["answer_range_tv_distance"] = round(
            _tv_distance(summary["answer_range_histogram"], ref_hist), 3
        )
        summary["num_references"] = len(references)

    return {"per_problem": per_problem, "summary": summary}
