"""
Agent 驱动的题目生成

把「被测 Agent」变成数据生产方：
    生成 prompt -> agent.run() -> 容错 JSON 解析 -> 统一字段 -> 落盘

设计要点：
- 一次只生成 1 题，解析失败只影响这一题（可重试），不会整批丢失；
- 解析器容忍 markdown 围栏、前后废话、LaTeX 未转义、裸换行、JSON 数组包一层；
- 生成结果保留 seed_id / attempts / 原始响应，便于审计。
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


GENERATOR_SYSTEM_PROMPT = """You are an expert AIME (American Invitational Mathematics Examination) problem author.
You write original, unambiguous, self-contained competition problems with integer answers between 0 and 999.
You always return a single valid JSON object and nothing else."""


GENERATION_PROMPT_TEMPLATE = """You are an expert AIME problem author.

{reference_block}
Write ONE original AIME-style problem.

Hard requirements:
1. The final answer MUST be a single integer between 0 and 999.
2. The problem must be self-contained: no images, no external data, no multiple choice.
3. It must have a unique answer and be solvable by a strong high-school competitor in a few steps.
4. Do NOT copy, translate, or lightly paraphrase the reference. Change the mathematical objects and the numbers.
5. The solution must be a complete step-by-step derivation that ends with the final answer.

Output format: return ONLY a JSON object, with no markdown fence and no commentary:
{{"problem": "<statement>", "answer": 123, "solution": "<step-by-step solution>"}}

JSON escaping: every LaTeX backslash must be escaped, i.e. write \\\\frac instead of \\frac.
"""


class GenerationParseError(ValueError):
    """模型输出无法解析成题目。"""


# --------------------------------------------------------------------- JSON


def _strip_fences(text: str) -> str:
    """去掉 markdown 代码围栏，保留其中内容。"""
    fence = re.search(r"```(?:json|JSON)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text.strip()


def _find_balanced(text: str) -> Optional[str]:
    """从文本中截取第一个配平的 JSON 对象/数组（忽略字符串里的括号）。"""
    start = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            break
    if start is None:
        return None

    opening = text[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False

    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opening:
            depth += 1
        elif ch == closing:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _repair_latex_escapes(text: str) -> str:
    """把 JSON 中非法的 LaTeX 转义（单反斜杠 frac -> 双反斜杠 frac）补齐。"""
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", text)


def _loads(text: str) -> Any:
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        return json.loads(_repair_latex_escapes(text), strict=False)


def parse_generation_response(text: str) -> Dict[str, Any]:
    """从模型回复中解析出题目对象。失败时抛 GenerationParseError。"""
    if not text or not text.strip():
        raise GenerationParseError("empty_response")

    candidate = _find_balanced(_strip_fences(text))
    if candidate is None:
        raise GenerationParseError("no_json_object_found")

    try:
        data = _loads(candidate)
    except json.JSONDecodeError as e:
        raise GenerationParseError(f"invalid_json: {e}") from e

    if isinstance(data, list):
        dicts = [x for x in data if isinstance(x, dict)]
        if not dicts:
            raise GenerationParseError("json_array_without_object")
        data = dicts[0]
    if not isinstance(data, dict):
        raise GenerationParseError(f"unexpected_json_type: {type(data).__name__}")

    problem = data.get("problem") or data.get("question") or data.get("statement")
    solution = data.get("solution") or data.get("reasoning") or data.get("answer_explanation")
    if not isinstance(problem, str) or not problem.strip():
        raise GenerationParseError("missing_problem")
    if not isinstance(solution, str) or not solution.strip():
        raise GenerationParseError("missing_solution")
    if "answer" not in data:
        raise GenerationParseError("missing_answer")

    return {
        "problem": problem.strip(),
        "answer": normalize_answer(data.get("answer")),
        "raw_answer": data.get("answer"),
        "solution": solution.strip(),
        "raw": data,
    }


def normalize_answer(value: Any) -> Any:
    """把 42 / "42" / 盒子包裹的 42 / 42.0 统一成 int；无法转换时原样返回。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace("$", "")
        match = re.search(r"-?\d+", cleaned)
        if match:
            return int(match.group())
    return value


# ---------------------------------------------------------------- generator


class ProblemGenerator:
    """用被测 Agent 生成 AIME 风格题目。"""

    def __init__(
        self,
        agent: Any,
        max_retries: int = 2,
        verbose: bool = True,
    ):
        """
        Args:
            agent: 任意实现 run(str) -> str 的 Agent
            max_retries: 解析失败后的额外尝试次数（总调用 = 1 + max_retries）
            verbose: 是否打印进度
        """
        if agent is None or not hasattr(agent, "run"):
            raise ValueError("agent 必须实现 run(user_input) -> str")
        self.agent = agent
        self.max_retries = max(0, int(max_retries))
        self.verbose = verbose
        self.reset_history = True  # 每次生成互相独立，避免上一题的对话污染下一题

    # ------------------------------------------------------------------ run

    def generate(
        self,
        seeds: Optional[Sequence[Dict[str, Any]]] = None,
        num_problems: Optional[int] = None,
        on_progress: Optional[Callable[[int, int, Optional[Dict[str, Any]]], None]] = None,
    ) -> Dict[str, Any]:
        """
        以 seeds 为「风格参考」生成题目。

        Args:
            seeds: 参考题目列表（可为空）；为空时不提供参考
            num_problems: 生成数量，默认等于 len(seeds)
            on_progress: 回调 (index, total, problem_or_None)

        Returns:
            {"problems": [...], "records": [...], "requested": n, "generated": m, "elapsed": s}
        """
        seeds = list(seeds or [])
        total = int(num_problems or len(seeds) or 0)
        if total <= 0:
            raise ValueError("num_problems 必须大于 0（或提供非空 seeds）")

        problems: List[Dict[str, Any]] = []
        records: List[Dict[str, Any]] = []
        start = time.time()

        for idx in range(total):
            seed = seeds[idx % len(seeds)] if seeds else None
            prompt = self._build_prompt(seed)
            error: Optional[str] = None
            attempts = 0
            item: Optional[Dict[str, Any]] = None
            last_response = ""
            t0 = time.time()

            for attempt in range(1 + self.max_retries):
                attempts = attempt + 1
                if self.verbose:
                    print(f"\n🧪 生成 {idx + 1}/{total}（第 {attempts} 次尝试）")
                if self.reset_history and hasattr(self.agent, "clear_history"):
                    self.agent.clear_history()
                try:
                    last_response = self.agent.run(prompt)
                except Exception as e:  # Agent 自身异常（如工具调用崩溃）
                    error = f"agent_error: {type(e).__name__}: {e}"
                    continue

                try:
                    parsed = parse_generation_response(last_response)
                    item = self._to_problem(parsed, idx, seed)
                    error = None
                    break
                except GenerationParseError as e:
                    error = str(e)
                    prompt = prompt + (
                        "\n\nYour previous reply could not be parsed. "
                        "Return ONLY the JSON object, with escaped LaTeX backslashes."
                    )

            record = {
                "index": idx,
                "seed_id": seed.get("problem_id") if seed else None,
                "attempts": attempts,
                "elapsed": round(time.time() - t0, 2),
                "ok": item is not None,
                "error": error,
                "raw_response": last_response,
            }
            records.append(record)

            if item is not None:
                problems.append(item)
                if self.verbose:
                    print(f"   ✓ 已生成 {item['problem_id']}（answer={item['answer']}）")
            elif self.verbose:
                print(f"   ✗ 失败: {error}")

            if on_progress:
                on_progress(idx, total, item)

        elapsed = round(time.time() - start, 2)
        if self.verbose:
            print(f"\n🧾 生成完成: {len(problems)}/{total} 成功，用时 {elapsed}s")

        return {
            "problems": problems,
            "records": records,
            "requested": total,
            "generated": len(problems),
            "elapsed": elapsed,
        }

    # -------------------------------------------------------------- helpers

    def _build_prompt(self, seed: Optional[Dict[str, Any]]) -> str:
        if seed and seed.get("problem"):
            reference_block = (
                "Reference problem (for style and difficulty calibration only; do NOT reuse its setup):\n"
                f"<reference>\n{seed['problem']}\n</reference>\n"
            )
        else:
            reference_block = (
                "No reference is provided. Pick a classic AIME topic "
                "(number theory, combinatorics, geometry, or algebra).\n"
            )
        return GENERATION_PROMPT_TEMPLATE.format(reference_block=reference_block)

    def _to_problem(self, parsed: Dict[str, Any], idx: int, seed: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "problem_id": f"gen_{idx:03d}",
            "problem": parsed["problem"],
            "answer": parsed["answer"],
            "solution": parsed["solution"],
            "difficulty": None,
            "topic": None,
            "seed_id": seed.get("problem_id") if seed else None,
            "source": "agent",
            "agent_name": getattr(self.agent, "name", "unknown"),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }


# ------------------------------------------------------------------ storage


def save_generated(
    problems: Sequence[Dict[str, Any]],
    output_path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """把生成结果写成可被 AIDataset 读取的 JSON。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "num_problems": len(problems),
            **(metadata or {}),
        },
        "problems": list(problems),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 生成题目已保存: {path}")
    return path
