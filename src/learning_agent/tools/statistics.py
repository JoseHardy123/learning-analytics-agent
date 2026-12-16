"""Deterministic statistics: all numbers the LLM is allowed to quote."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from ..config import AppConfig
from ..logging import get_logger
from ..memory.dao import LearningDAO
from ..schemas import ToolResult
from ..utils import parse_dt
from ..validation.evidence_checker import flatten_refs

log = get_logger("tools.statistics")

METRICS = (
    "eye_closed_ratio",
    "head_down_ratio",
    "head_away_ratio",
    "avg_head_pitch",
    "presence_ratio",
    "continuous_study_minutes",
)

METRIC_LABELS = {
    "eye_closed_ratio": "平均闭眼比例",
    "head_down_ratio": "低头时间占比",
    "head_away_ratio": "偏头时间占比",
    "avg_head_pitch": "平均头部俯仰角",
    "presence_ratio": "在岗比例",
    "continuous_study_minutes": "连续学习时长（分钟）",
}

OPS = ("aggregate", "distribution", "duration", "trend", "baseline", "compare")


class StatisticsTool:
    def __init__(self, dao: LearningDAO, config: AppConfig):
        self.dao = dao
        self.cfg = config

    # ------------------------------------------------------------------ api
    def run(
        self,
        op: str,
        student_id: str,
        start: str | datetime | None = None,
        end: str | datetime | None = None,
        metric: str | None = None,
        baseline_days: int | None = None,
        same_time_of_day: bool = True,
    ) -> ToolResult:
        if op not in OPS:
            return ToolResult(
                tool="statistics_query", ok=False, error=f"op 必须是 {OPS} 之一"
            )
        if op in ("trend", "compare") and metric and metric not in METRICS:
            return ToolResult(
                tool="statistics_query", ok=False, error=f"metric 必须是 {METRICS} 之一"
            )

        days = baseline_days or self.cfg.report.baseline_days
        end_dt = parse_dt(end) or datetime.now()
        start_dt = parse_dt(start) or end_dt.replace(hour=0, minute=0, second=0, microsecond=0)

        df = self._frame(student_id, start_dt, end_dt)
        if df.empty:
            return ToolResult(
                tool="statistics_query",
                ok=False,
                error=f"{start_dt:%Y-%m-%d %H:%M} 到 {end_dt:%H:%M} 没有视觉证据",
            )

        payload: dict[str, Any]
        if op == "aggregate":
            payload = self._aggregate(df, student_id, start_dt, end_dt)
        elif op == "distribution":
            payload = {
                "state_distribution": self._state_minutes(student_id, start_dt, end_dt),
                "expression_distribution": self._expression_share(df),
            }
        elif op == "duration":
            payload = {
                "state_minutes": self._state_minutes(student_id, start_dt, end_dt),
                "presence_minutes": round(self._presence_minutes(df), 1),
                "effective_study_minutes": round(self._effective_minutes(df), 1),
            }
        elif op == "trend":
            payload = self._trend(df, metric or "eye_closed_ratio")
        elif op == "baseline":
            payload = self._baseline(student_id, start_dt, days, same_time_of_day)
        else:  # compare
            payload = self._compare(
                df, student_id, start_dt, days, metric, same_time_of_day
            )

        payload["range"] = {
            "start": start_dt.strftime("%Y-%m-%d %H:%M"),
            "end": end_dt.strftime("%Y-%m-%d %H:%M"),
        }
        return ToolResult(
            tool="statistics_query",
            data=payload,
            refs=flatten_refs(payload, "statistics"),
        )

    # -------------------------------------------------------------- helpers
    def _frame(self, student_id: str, start: datetime, end: datetime) -> pd.DataFrame:
        rows = self.dao.fetch_evidence(student_id, start, end)
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["window_start"] = pd.to_datetime(df["window_start"], format="ISO8601").clip(lower=start)
        df["window_end"] = pd.to_datetime(df["window_end"], format="ISO8601").clip(upper=end)
        df["window_seconds"] = (df["window_end"] - df["window_start"]).dt.total_seconds()
        for metric in METRICS:
            if metric in df.columns:
                df[metric] = pd.to_numeric(df[metric], errors="coerce").fillna(0.0)
        return df.sort_values("window_start").reset_index(drop=True)

    def _presence_minutes(self, df: pd.DataFrame) -> float:
        return float((df["presence_ratio"] * df["window_seconds"]).sum() / 60.0)

    def _effective_minutes(self, df: pd.DataFrame) -> float:
        thr = self.cfg.perception.presence_threshold
        return float(df.loc[df["presence_ratio"] >= thr, "window_seconds"].sum() / 60.0)

    def _aggregate(
        self, df: pd.DataFrame, student_id: str, start: datetime, end: datetime
    ) -> dict[str, Any]:
        span_minutes = float(df["window_seconds"].sum() / 60.0)
        presence_minutes = self._presence_minutes(df)
        effective = self._effective_minutes(df)

        metrics = {
            metric: round(float(df[metric].mean()), 4)
            for metric in METRICS
            if metric in df.columns
        }
        expression = self._expression_share(df)

        return {
            "window_count": int(len(df)),
            "span_minutes": round(span_minutes, 1),
            "presence_minutes": round(presence_minutes, 1),
            "effective_study_minutes": round(effective, 1),
            "absence_minutes": round(max(0.0, span_minutes - presence_minutes), 1),
            "metrics": metrics,
            "expression_distribution": expression,
            "max_continuous_study_minutes": round(
                float(df["continuous_study_minutes"].max()), 1
            )
            if "continuous_study_minutes" in df.columns
            else 0.0,
            "low_focus_periods": self._low_focus_periods(df),
            "state_minutes": self._state_minutes(student_id, start, end),
        }

    @staticmethod
    def _expression_share(df: pd.DataFrame) -> dict[str, float]:
        if "expression_distribution" not in df.columns:
            return {}
        totals: dict[str, float] = {}
        for value in df["expression_distribution"]:
            if not isinstance(value, dict):
                continue
            for key, prob in value.items():
                totals[key] = totals.get(key, 0.0) + float(prob)
        count = max(1, len(df))
        return {key: round(value / count, 4) for key, value in sorted(totals.items())}

    def _low_focus_periods(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        mask = (df["eye_closed_ratio"] >= 0.35) | (df["head_down_ratio"] >= 0.6)
        periods: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        step = timedelta(0)

        for _, row in df.loc[mask].iterrows():
            if current is None or row["window_start"] - current["_last"] > step:
                if current is not None:
                    periods.append(current)
                current = {
                    "start": row["window_start"].strftime("%H:%M"),
                    "end": row["window_end"].strftime("%H:%M"),
                    "_last": row["window_end"],
                    "windows": 1,
                }
            else:
                current["end"] = row["window_end"].strftime("%H:%M")
                current["windows"] += 1
                current["_last"] = row["window_end"]
        if current is not None:
            periods.append(current)

        return [
            {"start": p["start"], "end": p["end"], "windows": p["windows"]}
            for p in periods
        ][:12]

    def _state_minutes(
        self, student_id: str, start: datetime, end: datetime
    ) -> dict[str, float]:
        rows = self.dao.fetch_student_states(student_id, start, end)
        if not rows:
            return {}
        totals: dict[str, float] = {}
        for row in rows:
            ws = parse_dt(row.get("window_start") or row["timestamp"])
            we = parse_dt(row.get("window_end")) or (
                ws + timedelta(seconds=60) if ws else None
            )
            minutes = max(0, (min(end, we) - max(start, ws)).total_seconds()) / 60.0 if ws and we else 1.0
            state = str(row["learning_state"])
            totals[state] = totals.get(state, 0.0) + minutes
        return {k: round(v, 1) for k, v in sorted(totals.items(), key=lambda kv: -kv[1])}

    def _trend(self, df: pd.DataFrame, metric: str) -> dict[str, Any]:
        if metric not in df.columns:
            return {"metric": metric, "points": [], "note": "该指标无数据"}
        series = (
            df.assign(day=df["window_start"].dt.date)
            .groupby("day")[metric]
            .mean()
            .sort_index()
        )
        points = [
            {"date": str(day), "value": round(float(value), 4)}
            for day, value in series.items()
        ]
        slope = 0.0
        if len(series) >= 2:
            xs = np.arange(len(series), dtype=float)
            ys = series.to_numpy(dtype=float)
            slope = float(np.polyfit(xs, ys, 1)[0])
        direction = "stable"
        if slope > 0.01:
            direction = "increasing"
        elif slope < -0.01:
            direction = "decreasing"
        return {
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "points": points,
            "slope_per_day": round(slope, 4),
            "direction": direction,
        }

    def _baseline(
        self,
        student_id: str,
        ref_time: datetime,
        days: int,
        same_time_of_day: bool = True,
    ) -> dict[str, Any]:
        start = ref_time - timedelta(days=days + 1)
        end = ref_time - timedelta(days=1)
        df = self._frame(student_id, start, end)
        if df.empty:
            return {"days": 0, "note": "历史数据不足，无法建立个人基线"}

        if same_time_of_day:
            hour = ref_time.hour
            same_hour = df[(df["window_start"].dt.hour >= hour - 2) & (df["window_start"].dt.hour <= hour + 2)]
            if len(same_hour) >= 3:
                df = same_hour

        stats = {}
        for metric in METRICS:
            values = df[metric].to_numpy(dtype=float)
            stats[metric] = {
                "mean": round(float(values.mean()), 4),
                "std": round(float(values.std(ddof=0)), 4),
                "count": int(values.size),
            }
        active_days = int(df["window_start"].dt.date.nunique())
        payload: dict[str, Any] = {
            "days": active_days,
            "same_time_of_day": same_time_of_day,
            "metrics": stats,
        }
        if active_days < 3:
            payload["note"] = "历史数据少于 3 天，基线仅供参考"
        return payload

    def _compare(
        self,
        df: pd.DataFrame,
        student_id: str,
        ref_time: datetime,
        days: int,
        metric: str | None,
        same_time_of_day: bool = True,
    ) -> dict[str, Any]:
        metrics = [metric] if metric else list(METRICS)
        baseline = self._baseline(student_id, ref_time, days, same_time_of_day)
        base_metrics = baseline.get("metrics", {})
        comparisons = {}
        for name in metrics:
            if name not in df.columns:
                continue
            current = float(df[name].mean())
            base = base_metrics.get(name)
            if not base:
                continue
            std = base["std"] or 1e-9
            delta = current - base["mean"]
            comparisons[name] = {
                "label": METRIC_LABELS.get(name, name),
                "current": round(current, 4),
                "baseline_mean": round(base["mean"], 4),
                "delta": round(delta, 4),
                "zscore": round(delta / std, 2) if std > 1e-6 else None,
                "pct_change": round(delta / base["mean"] * 100, 1)
                if base["mean"] > 1e-6
                else None,
            }
        return {
            "metric_comparison": comparisons,
            "baseline": baseline,
            "current_window_count": int(len(df)),
        }
