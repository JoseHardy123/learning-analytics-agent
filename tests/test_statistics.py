from datetime import date, datetime, time, timedelta

import pytest

from learning_agent.tools.statistics import StatisticsTool

from .conftest import make_evidence, seed_windows


@pytest.fixture
def stats_tool(dao, config):
    return StatisticsTool(dao, config)


def test_aggregate_minutes(dao, config, stats_tool):
    seed_windows(dao, count=3, hour=9, presence=0.9)
    start = datetime.combine(date.today(), time(9, 0))
    result = stats_tool.run("aggregate", "student_test", start=start,
                            end=start + timedelta(hours=3))

    assert result.ok
    data = result.data
    assert data["window_count"] == 3
    assert data["span_minutes"] == pytest.approx(180.0)
    assert data["presence_minutes"] == pytest.approx(162.0)
    assert data["effective_study_minutes"] == pytest.approx(180.0)
    assert data["absence_minutes"] == pytest.approx(18.0)
    assert data["max_continuous_study_minutes"] == pytest.approx(30.0)


def test_aggregate_empty_range_returns_error(stats_tool):
    result = stats_tool.run("aggregate", "nobody")
    assert not result.ok
    assert "没有视觉证据" in result.error


def test_low_focus_periods(stats_tool, dao):
    start = datetime.combine(date.today(), time(13, 0))
    for i in range(3):
        dao.insert_evidence(
            make_evidence(
                start=start + timedelta(minutes=i),
                minutes=1,
                eye_closed=0.5,
                head_down=0.7,
            )
        )
    dao.insert_evidence(
        make_evidence(start=start + timedelta(minutes=3), minutes=1, eye_closed=0.05)
    )

    result = stats_tool.run(
        "aggregate", "student_test", start=start, end=start + timedelta(minutes=10)
    )
    periods = result.data["low_focus_periods"]
    assert len(periods) == 1
    assert periods[0]["start"] == "13:00"
    assert periods[0]["end"] == "13:03"


def test_compare_against_baseline(dao, stats_tool):
    today = date.today()
    # baseline: three quiet afternoons
    for days_ago in (1, 2, 3):
        seed_windows(dao, count=2, day=today - timedelta(days=days_ago), hour=15, eye_closed=0.10)
    # today: much more blinking
    seed_windows(dao, count=2, hour=15, eye_closed=0.40)

    start = datetime.combine(today, time(15, 0))
    result = stats_tool.run(
        "compare", "student_test", start=start, end=start + timedelta(hours=2),
        baseline_days=7,
    )
    assert result.ok
    comparison = result.data["metric_comparison"]["eye_closed_ratio"]
    assert comparison["current"] == pytest.approx(0.4, abs=1e-6)
    assert comparison["baseline_mean"] == pytest.approx(0.1, abs=1e-6)
    assert comparison["delta"] == pytest.approx(0.3, abs=1e-6)
    assert comparison["zscore"] is None or comparison["zscore"] > 0


def test_trend_direction(dao, stats_tool):
    today = date.today()
    for offset, value in ((2, 0.1), (1, 0.2), (0, 0.3)):
        day = today - timedelta(days=offset)
        seed_windows(dao, count=1, day=day, hour=10, eye_closed=value)

    start = datetime.combine(today - timedelta(days=3), time(0, 0))
    result = stats_tool.run(
        "trend", "student_test", start=start, end=datetime.now(),
        metric="eye_closed_ratio",
    )
    assert result.ok
    assert result.data["direction"] == "increasing"
    assert len(result.data["points"]) == 3


def test_invalid_op(stats_tool):
    result = stats_tool.run("bogus", "student_test")
    assert not result.ok


def test_refs_are_prefixed(stats_tool, dao):
    seed_windows(dao, count=1)
    result = stats_tool.run("aggregate", "student_test")
    assert any(ref.startswith("statistics.") for ref in result.refs)