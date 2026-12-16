"""Deterministic checks for LLM output (schema, enums, evidence, numbers)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ..schemas import AnalysisResult, ExpressionState, LearningState
from .evidence_checker import EvidenceChecker


@dataclass
class ValidationOutcome:
    status: str  # passed | retry | fallback
    errors: list[str] = field(default_factory=list)
    parsed: AnalysisResult | None = None
    raw: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "passed"


_LEARNING_ALIASES = {
    "tired": "fatigued",
    "fatigue": "fatigued",
    "exhausted": "fatigued",
    "drowsy": "fatigued",
    "focus": "focused",
    "concentrated": "focused",
    "engaged": "focused",
    "distract": "distracted",
    "distraction": "distracted",
    "off_task": "distracted",
    "away": "absent",
    "left": "absent",
    "missing": "absent",
    "unknown": "uncertain",
    "unsure": "uncertain",
}

_EXPRESSION_ALIASES = {
    "positive_neutral": "neutral",
    "happy": "positive",
    "neutral_positive": "positive",
    "sad": "negative",
    "negative_neutral": "neutral_negative",
    "neutral_negative_expression": "neutral_negative",
}


def _coerce_learning_state(value: Any) -> Any:
    allowed = {state.value for state in LearningState}
    if not isinstance(value, str):
        return value
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    if key in allowed:
        return key
    if key in _LEARNING_ALIASES:
        return _LEARNING_ALIASES[key]
    for stem, mapped in (
        ("fatigu", "fatigued"),
        ("distract", "distracted"),
        ("focus", "focused"),
        ("absenc", "absent"),
        ("absent", "absent"),
        ("uncertain", "uncertain"),
    ):
        if stem in key:
            return mapped
    return value


def _coerce_expression_state(value: Any) -> Any:
    allowed = {state.value for state in ExpressionState}
    if not isinstance(value, str):
        return value
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    if key in allowed:
        return key
    if key in _EXPRESSION_ALIASES:
        return _EXPRESSION_ALIASES[key]
    has_neutral = "neutral" in key
    has_negative = "neg" in key or "sad" in key
    if has_neutral and has_negative:
        return "neutral_negative"
    if "pos" in key or "happy" in key:
        return "positive"
    if has_negative:
        return "negative"
    if has_neutral:
        return "neutral"
    return "uncertain"


def _coerce_confidence(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return max(0.0, min(1.0, number))


def normalise_analysis_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Repair near-miss model output before strict validation.

    Small models emit ``neutral_positive`` or ``tired``; that is a vocabulary
    problem, not a factual one, so we map it instead of throwing the answer away.
    """
    out = dict(data)
    if "learning_state" in out:
        out["learning_state"] = _coerce_learning_state(out["learning_state"])
    if "expression_state" in out:
        out["expression_state"] = _coerce_expression_state(out["expression_state"])
    for key in ("learning_state_confidence", "expression_confidence"):
        if key in out:
            out[key] = _coerce_confidence(out[key])
    for key in ("evidence", "evidence_refs"):
        value = out.get(key)
        if isinstance(value, str):
            out[key] = [value]
    return out


class SchemaValidator:
    """Three-layer validation for the state-analysis task.

    1. JSON + pydantic schema (enums, ranges);
    2. evidence_refs must exist in the tool results;
    3. deterministic cross-checks against the visual evidence (no contradictions).
    """

    def __init__(self, allowed_refs: list[str]):
        self.evidence_checker = EvidenceChecker(allowed_refs)

    def validate(
        self, raw: str, payload: dict[str, Any] | None = None
    ) -> ValidationOutcome:
        from ..llm.json_utils import extract_json

        data = extract_json(raw)
        if data is None:
            return ValidationOutcome("retry", ["输出不是合法 JSON 对象"], None, raw)

        try:
            parsed = AnalysisResult.model_validate(normalise_analysis_payload(data))
        except ValidationError as exc:
            errors = [
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            ]
            return ValidationOutcome("retry", errors, None, raw)

        if not parsed.evidence or not parsed.evidence_refs:
            return ValidationOutcome("retry", ["evidence_refs 和 evidence 不得为空"], parsed, raw)
        unknown = self.evidence_checker.check(parsed.evidence_refs)
        if unknown:
            return ValidationOutcome(
                "retry",
                [f"evidence_refs 引用了不存在的字段: {', '.join(unknown)}"],
                parsed,
                raw,
            )

        if payload:
            contradictions = self._cross_check(parsed, payload)
            if contradictions:
                return ValidationOutcome("retry", contradictions, parsed, raw)

        return ValidationOutcome("passed", [], parsed, raw)

    # ------------------------------------------------------------- internal
    @staticmethod
    def _cross_check(parsed: AnalysisResult, payload: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        visual = payload.get("visual_evidence") or {}
        statistics = payload.get("statistics") or {}
        quality = str(visual.get("evidence_quality", "high"))
        eye = float(visual.get("eye_closed_ratio", 0.0) or 0.0)
        down = float(visual.get("head_down_ratio", 0.0) or 0.0)
        away = float(visual.get("head_away_ratio", 0.0) or 0.0)
        state = parsed.learning_state.value

        comparison = (statistics.get("baseline_comparison") or {}).get(
            "metric_comparison"
        ) or {}

        def zscore(name: str) -> float | None:
            item = comparison.get(name) or {}
            value = item.get("zscore")
            return None if value is None else float(value)

        eye_z, down_z = zscore("eye_closed_ratio"), zscore("head_down_ratio")
        above_baseline = (eye_z is None or eye_z >= 1.0) and (
            down_z is None or down_z >= 1.0
        )

        if state == "absent":
            errors.append("absent 只能由离岗规则判定")
        if state != "uncertain" and quality == "low":
            errors.append("视觉证据质量为 low，必须输出 uncertain")
        if (
            state in ("focused", "normal")
            and eye >= 0.30
            and down >= 0.50
            and above_baseline
        ):
            errors.append(
                "闭眼比例与低头比例均显著升高且高于个人基线，不能判定为 focused/normal，"
                "应判为 fatigued 或 uncertain"
            )
        if state == "focused" and away >= 0.35:
            errors.append("偏头比例较高，不能判定为 focused，应判为 distracted 或 uncertain")
        if (
            state != "uncertain"
            and parsed.expression_state.value != "uncertain"
            and parsed.learning_state_confidence < 0.35
        ):
            errors.append("置信度过低时应输出 uncertain")
        fields = {
            "闭眼": ("eye_closed_ratio", 100), "低头": ("head_down_ratio", 100),
            "偏头": ("head_away_ratio", 100), "在岗": ("presence_ratio", 100),
            "连续学习": ("continuous_study_minutes", 1),
            "连续离岗": ("continuous_absence_minutes", 1),
        }
        for claim in parsed.evidence:
            for part in re.split("[，,；。]", claim):
                if not _NUMBER_RE.search(part):
                    continue
                found = [item for label, item in fields.items() if label in part]
                nums = _NUMBER_RE.findall(part)
                if len(found) != 1 or len(nums) != 1:
                    errors.append("证据含无法绑定字段的数字，请只给定性描述")
                    continue
                key, scale = found[0]
                unit = "%" if scale == 100 else "分钟"
                if (key not in visual or f"visual.{key}" not in parsed.evidence_refs
                        or unit not in part or abs(float(nums[0]) - float(visual[key])*scale) > 0.51):
                    errors.append(f"证据数字与 {key} 不一致")
        return errors


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_DATE_RE = re.compile(
    r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}\s*日?|\d{1,2}:\d{2}(?::\d{2})?"
)


def _strip_dates(text: str) -> str:
    """Dates and clock times are not data claims; scanning them yields "-15"."""
    return _DATE_RE.sub(" ", text)


def _collect_numbers(value: Any, out: list[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        out.append(float(value))
    elif isinstance(value, dict):
        for child in value.values():
            _collect_numbers(child, out)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _collect_numbers(child, out)
    elif isinstance(value, str):
        for match in _NUMBER_RE.findall(value):
            try:
                out.append(float(match))
            except ValueError:
                pass


def _lookup(stats: dict[str, Any], path: str) -> float | None:
    key = path[len("statistics.") :] if path.startswith("statistics.") else path
    node: Any = stats
    for part in key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return float(node) if isinstance(node, (int, float)) else None


def check_referenced_numbers(
    referenced: dict[str, float], stats: dict[str, Any], tol: float = 0.01
) -> list[str]:
    """Every referenced number must match the statistics tool exactly."""
    errors: list[str] = []
    for key, value in referenced.items():
        actual = _lookup(stats, key)
        if actual is None:
            errors.append(f"referenced_numbers 中的 {key} 不在统计数据中")
        elif abs(actual - float(value)) > max(tol, abs(actual) * 1e-3):
            errors.append(f"{key} 报告值 {value} 与统计值 {actual} 不一致")
    return errors


def _expand_pool(numbers: list[float]) -> set[float]:
    """Allow natural prose renderings of a statistic without allowing invention.

    - percentages of ratios (0.42 -> "42%")
    - hour/minute decomposition of long minute values (314 -> "5 小时 14 分钟")
    - one/two-decimal rounding
    """
    pool: set[float] = set()
    for value in numbers:
        pool.add(round(value, 4))
        pool.add(round(value, 1))
        pool.add(round(value, 2))
        if 0 <= value <= 1:
            pool.add(round(value * 100, 2))
            pool.add(round(value * 100))
        if value > 60:
            pool.add(float(int(value // 60)))
            pool.add(float(int(value % 60)))
            pool.add(round(value / 60.0, 1))
    return pool


def untraceable_numbers(
    texts: list[str], stats: dict[str, Any], referenced: dict[str, float]
) -> list[str]:
    """Numbers in prose that cannot be traced back to statistics.

    Small integers (<= 12, e.g. "3 条建议") and years are exempt.
    """
    raw_numbers: list[float] = []
    _collect_numbers(stats, raw_numbers)
    _collect_numbers(referenced, raw_numbers)
    pool = _expand_pool(raw_numbers)

    found: list[str] = []
    for text in texts:
        for token in _NUMBER_RE.findall(_strip_dates(text or "")):
            try:
                value = float(token)
            except ValueError:
                continue
            if abs(value) <= 12 or value >= 2000:
                continue
            if any(abs(value - candidate) <= 0.051 for candidate in pool):
                continue
            found.append(token)
    return sorted(set(found))


def validate_report_payload(
    payload: dict[str, Any], stats: dict[str, Any]
) -> list[str]:
    from ..schemas import DailyReportPayload

    try:
        report = DailyReportPayload.model_validate(payload)
    except ValidationError as exc:
        return [f"日报 JSON 结构错误: {err['msg']}" for err in exc.errors()][:5]

    errors = check_referenced_numbers(report.referenced_numbers, stats)
    # Suggestions are advice, not data claims ("每 50 分钟休息" is legitimate),
    # so only the narrative sections are screened for untraceable numbers.
    # referenced_numbers are excluded from the traceability pool: they are
    # checked against ``stats`` above, and must not vouch for themselves.
    texts = [report.summary, *report.highlights, *report.concerns]
    metrics = {"在岗": "presence_minutes", "离岗": "absence_minutes",
               "有效学习": "effective_study_minutes", "最长连续学习": "max_continuous_study_minutes"}
    for text in texts:
        for part in re.split("[，,。；]", text):
            numbers = _NUMBER_RE.findall(part)
            if not numbers:
                continue
            keys = [key for label, key in metrics.items() if label in part]
            if (len(keys) != 1 or len(numbers) != 1 or "分钟" not in part
                    or keys[0] not in stats or abs(float(numbers[0]) - stats[keys[0]]) > 0.051
                    or not any(ref.removeprefix("statistics.") == keys[0] for ref in report.referenced_numbers)):
                errors.append("日报数字无法绑定到正确指标，请用定性描述")
    stray = untraceable_numbers(texts, stats, {})
    if stray:
        errors.append(f"报告中出现无法追溯的数字: {', '.join(stray)}")
    return errors


def payload_dict(raw: str) -> dict[str, Any] | None:
    from ..llm.json_utils import extract_json

    return extract_json(raw)


def dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
