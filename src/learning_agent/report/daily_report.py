"""Daily report rendering and deterministic template fallback."""

from __future__ import annotations

from datetime import date
from typing import Any

from ..utils import fmt_minutes


def _state_lines(state_minutes: dict[str, float]) -> list[str]:
    labels = {
        "focused": "专注",
        "normal": "正常",
        "distracted": "分心",
        "fatigued": "疲劳",
        "absent": "离岗",
        "uncertain": "不确定",
    }
    lines = []
    for state, minutes in state_minutes.items():
        if minutes <= 0:
            continue
        lines.append(f"- {labels.get(state, state)}：{fmt_minutes(minutes)}")
    return lines


def render_markdown(
    payload: dict[str, Any],
    stats: dict[str, Any],
    report_date: date | str,
    student_id: str,
    fallback: bool = False,
) -> str:
    header = f"# 学习日报 · {report_date}"
    if fallback:
        header += "（模板降级生成）"

    lines = [header, "", f"学生：{student_id}", ""]
    summary = payload.get("summary") or ""
    if summary:
        lines += [summary, ""]

    for title, key in (("今日亮点", "highlights"), ("需要关注", "concerns"), ("改进建议", "suggestions")):
        items = payload.get(key) or []
        if items:
            lines.append(f"## {title}")
            lines.extend(f"- {item}" for item in items)
            lines.append("")

    key_stats = stats.get("key_numbers") or {
        key: stats.get(key, 0)
        for key in (
            "effective_study_minutes",
            "presence_minutes",
            "absence_minutes",
            "max_continuous_study_minutes",
        )
    }
    if any(key_stats.values()):
        lines.append("## 关键数据（程序统计）")
        lines.append(f"- 在岗达标窗口时长：{fmt_minutes(key_stats.get('effective_study_minutes', 0))}")
        lines.append(f"- 在岗时长：{fmt_minutes(key_stats.get('presence_minutes', 0))}")
        lines.append(f"- 离岗时长：{fmt_minutes(key_stats.get('absence_minutes', 0))}")
        lines.append(f"- 最长连续学习：{fmt_minutes(key_stats.get('max_continuous_study_minutes', 0))}")
        lines.append("")

    if stats.get("span_minutes"):
        covered = sum((stats.get("state_minutes") or {}).values())
        lines.append(f"已分析窗口覆盖 {covered:.1f} / {stats['span_minutes']:.1f} 分钟。未分析时段不推断状态。")
        lines.append("")
    state_lines = _state_lines(stats.get("state_minutes") or {})
    if state_lines:
        lines.append("## 状态时长")
        lines += state_lines
        lines.append("")

    periods = stats.get("low_focus_periods") or []
    if periods:
        lines.append("## 低专注时段")
        lines.append(
            "- " + "、".join(f"{p['start']}-{p['end']}" for p in periods[:6])
        )
        lines.append("")

    baseline = stats.get("baseline_changes") or []
    if baseline:
        lines.append("## 与个人基线对比")
        lines.extend(f"- {item}" for item in baseline)
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def template_payload(stats: dict[str, Any]) -> dict[str, Any]:
    """Deterministic report used when the LLM output fails validation twice."""
    key = stats.get("key_numbers") or stats
    effective = key.get("effective_study_minutes", 0)
    absence = key.get("absence_minutes", 0)
    focused = (stats.get("state_minutes") or {}).get("focused", 0)
    fatigued = (stats.get("state_minutes") or {}).get("fatigued", 0)

    summary = (
        f"今日在岗达标窗口累计 {fmt_minutes(effective)}，离岗 {fmt_minutes(absence)}。"
        f"专注状态累计 {fmt_minutes(focused)}，疲劳状态累计 {fmt_minutes(fatigued)}。"
        "以上数据由程序统计生成，模型输出未通过校验，故使用模板报告。"
    )
    concerns = []
    if fatigued > 30:
        concerns.append(f"疲劳状态累计 {fmt_minutes(fatigued)}，建议安排中途休息")
    if absence > 60:
        concerns.append(f"离岗时间较长（{fmt_minutes(absence)}），注意学习连续性")
    if not concerns:
        concerns.append("暂无明显异常，保持当前节奏")

    return {
        "summary": summary,
        "highlights": [f"在岗达标窗口时长 {fmt_minutes(effective)}"],
        "concerns": concerns,
        "suggestions": ["每 50 分钟起身活动 5 分钟", "把最困难的任务放在专注度最高的时段"],
        "referenced_numbers": {
            "effective_study_minutes": effective,
            "absence_minutes": absence,
            "focused_minutes": focused,
            "fatigued_minutes": fatigued,
        },
    }
