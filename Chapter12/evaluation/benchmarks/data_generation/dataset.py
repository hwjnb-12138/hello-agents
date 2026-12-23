"""
AIME 数据集加载器

支持：
- 从 HuggingFace 加载 AIME 真题（按年份映射仓库，lazy import）
- 加载 agent 生成的题目（兼容 list / {"problems": [...]} / JSONL）
- 统一字段、补齐缺失字段，并把可疑数据留给 validation 层判定
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


# 年份 -> HuggingFace 仓库
SUPPORTED_YEARS: Dict[int, str] = {
    2025: "math-ai/aime25",
    2024: "Maxwell-Jia/AIME_2024",
    2023: "Maxwell-Jia/AIME_2023",
}

# 只下载可能包含题目的文件，避免整仓拉取
_ALLOW_PATTERNS = ["*.jsonl", "*.json", "*.parquet", "README.md"]


class AIDataset:
    """AIME 数据集加载器"""

    def __init__(
        self,
        dataset_type: str = "generated",  # "generated" or "real"
        data_path: Optional[str] = None,
        year: Optional[int] = None,  # 用于真题数据，如 2023/2024/2025
        cache_dir: Optional[str] = None,
        repo_id: Optional[str] = None,
        revision: Optional[str] = None,
    ):
        """
        Args:
            dataset_type: "generated"（本地生成数据）或 "real"（HuggingFace 真题）
            data_path: 本地数据路径（generated 必填）
            year: AIME 年份（real 使用），默认 2025
            cache_dir: HuggingFace 缓存目录，默认 ./data/aime（放在工作区内）
            repo_id: 直接指定 HF 仓库，覆盖 year 映射
            revision: 可选，固定 HF commit，保证可复现
        """
        self.dataset_type = dataset_type
        self.data_path = data_path
        self.year = year if year is not None else (2025 if dataset_type == "real" else None)
        self.cache_dir = str(Path(cache_dir or os.path.join("data", "aime")).expanduser().resolve())
        self.repo_id = repo_id
        self.revision = revision

        self.problems: List[Dict[str, Any]] = []
        self.load_errors: List[str] = []

    # ------------------------------------------------------------------ load

    def load(self) -> List[Dict[str, Any]]:
        """加载数据集，统一返回题目列表。"""
        if self.dataset_type == "generated":
            self.problems = self._load_generated_data()
        elif self.dataset_type == "real":
            self.problems = self._load_real_data()
        else:
            raise ValueError(f"Unknown dataset_type: {self.dataset_type}")
        return self.problems

    # ------------------------------------------------------------- generated

    def _load_generated_data(self) -> List[Dict[str, Any]]:
        if not self.data_path:
            raise ValueError("data_path is required for generated dataset")
        path = Path(self.data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        print(f"📥 加载生成数据: {path}")
        records = self._read_records(path)
        if not records:
            raise ValueError(f"生成数据为空或格式不受支持: {path}")

        problems = []
        for idx, item in enumerate(records):
            if not isinstance(item, dict):
                self.load_errors.append(f"record {idx} 不是对象，已跳过")
                continue
            problems.append(self._normalize_record(item, idx, prefix="gen"))

        self.problems = problems
        print(f"✅ 加载了 {len(problems)} 个生成题目")
        return problems

    # ------------------------------------------------------------------ real

    def _load_real_data(self) -> List[Dict[str, Any]]:
        repo_id = self.repo_id or SUPPORTED_YEARS.get(self.year)
        if not repo_id:
            raise ValueError(
                f"不支持的 AIME 年份: {self.year}。可用年份: {sorted(SUPPORTED_YEARS)}，"
                "或直接传 repo_id='org/name'"
            )

        # 可选依赖放在函数内，避免 import evaluation 时被 huggingface_hub 绑死
        from huggingface_hub import snapshot_download

        print(f"📥 从HuggingFace加载AIME {self.year}真题: {repo_id}")
        local_dir = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            cache_dir=self.cache_dir,
            allow_patterns=_ALLOW_PATTERNS,
            revision=self.revision,
        )

        files = sorted(Path(local_dir).rglob("*.jsonl")) + sorted(Path(local_dir).rglob("*.json"))
        if not files:
            raise FileNotFoundError(f"{repo_id} 中没有找到 JSON/JSONL 数据文件")

        # 优先 test / validation / train，其余按文件名排序
        def _priority(p: Path) -> tuple:
            name = p.name.lower()
            for i, key in enumerate(("test", "validation", "train")):
                if key in name:
                    return (i, name)
            return (9, name)

        data_file = sorted(files, key=_priority)[0]
        print(f"   ✓ 数据文件: {data_file.name}")

        records = self._read_records(data_file)
        problems = []
        for idx, item in enumerate(records):
            if not isinstance(item, dict):
                self.load_errors.append(f"record {idx} 不是对象，已跳过")
                continue
            problems.append(self._normalize_record(item, idx, prefix=f"aime{self.year}"))

        if not problems:
            raise ValueError(f"{repo_id} 解析后没有题目")

        self.problems = problems
        print(f"✅ 加载了 {len(problems)} 个 AIME {self.year} 真题")
        return problems

    # --------------------------------------------------------------- helpers

    def _read_records(self, path: Path) -> List[Any]:
        """读取 JSONL / JSON（list 或 含列表字段的 dict）。"""
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            rows = []
            for lineno, line in enumerate(text.splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    self.load_errors.append(f"{path.name}:{lineno} JSON 解析失败: {e}")
            return rows

        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            # 兼容 {"problems": [...]} / {"data": [...]} / {"test": [...]}
            for key in ("problems", "data", "records", "items", "test", "examples"):
                value = data.get(key)
                if isinstance(value, list):
                    return value
            # 单个对象
            return [data]
        raise ValueError(f"无法识别的数据结构: {type(data).__name__}")

    def _normalize_record(self, item: Dict[str, Any], idx: int, prefix: str) -> Dict[str, Any]:
        """统一字段名（兼容 AIME 大小写两种 schema），并保留生成侧附加字段。"""
        problem = item.get("problem") or item.get("Problem") or item.get("question") or ""
        answer = item.get("answer", item.get("Answer"))
        solution = item.get("solution") or item.get("Solution") or item.get("reasoning") or ""

        # 能转 int 就转（AIME 答案为 0-999 整数）
        if isinstance(answer, str):
            stripped = answer.strip().replace(",", "")
            if stripped.isdigit():
                answer = int(stripped)

        record = {
            "problem_id": item.get("problem_id") or item.get("id") or f"{prefix}_{idx}",
            "problem": problem if isinstance(problem, str) else str(problem),
            "answer": answer,
            "solution": solution if isinstance(solution, str) else str(solution),
            "difficulty": item.get("difficulty"),
            "topic": item.get("topic") or item.get("category"),
        }
        # 生成侧元数据（seed_id / agent_name / generated_at 等）
        for key in ("seed_id", "seed_problem_id", "agent_name", "generated_at", "source", "attempts"):
            if key in item:
                record[key] = item[key]
        return record

    # ----------------------------------------------------------------- query

    def get_problem(self, problem_id: str) -> Optional[Dict[str, Any]]:
        for problem in self.problems:
            if problem["problem_id"] == problem_id:
                return problem
        return None

    def get_problems_by_topic(self, topic: str) -> List[Dict[str, Any]]:
        return [p for p in self.problems if p.get("topic") == topic]

    def get_problems_by_difficulty(self, min_diff: int, max_diff: int) -> List[Dict[str, Any]]:
        return [
            p for p in self.problems
            if isinstance(p.get("difficulty"), (int, float)) and min_diff <= p["difficulty"] <= max_diff
        ]

    def __len__(self) -> int:
        return len(self.problems)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.problems[idx]
