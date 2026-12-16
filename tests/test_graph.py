import json
from datetime import date

from learning_agent.graph.build import LearningAgent

from .conftest import ScriptedLLM, make_evidence, seed_windows, valid_analysis


def make_agent(config, dao, llm) -> LearningAgent:
    return LearningAgent(config, llm=llm, dao=dao, enable_semantic=False)


def test_analysis_passes_and_persists(config, dao):
    seed_windows(dao, count=2, hour=9, eye_closed=0.4, study_minutes=95)
    llm = ScriptedLLM([valid_analysis()])
    agent = make_agent(config, dao, llm)

    result = agent.analyze()

    assert result["validation_status"] == "passed"
    assert result["analysis"]["learning_state"] == "fatigued"
    rows = dao.fetch_student_states("student_test")
    assert len(rows) == 1
    assert rows[0]["evidence_refs"] == [
        "visual.eye_closed_ratio",
        "visual.continuous_study_minutes",
    ]


def test_analysis_retries_then_passes(config, dao):
    seed_windows(dao, count=1)
    llm = ScriptedLLM(["not json at all", valid_analysis()])
    result = make_agent(config, dao, llm).analyze()

    assert result["validation_status"] == "passed"
    assert result["retry_count"] == 1
    assert len(llm.calls) == 2


def test_analysis_falls_back_to_uncertain(config, dao):
    seed_windows(dao, count=1)
    llm = ScriptedLLM(["{}", "{}"])
    result = make_agent(config, dao, llm).analyze()

    assert result["validation_status"] == "fallback"
    assert result["analysis"]["learning_state"] == "uncertain"
    assert result["analysis"]["learning_state_confidence"] <= 0.3


def test_unknown_evidence_ref_triggers_retry(config, dao):
    seed_windows(dao, count=1)
    bad = valid_analysis(evidence_refs=["visual.not_a_field"])
    llm = ScriptedLLM([bad, valid_analysis()])
    result = make_agent(config, dao, llm).analyze()

    assert result["validation_status"] == "passed"
    assert result["retry_count"] == 1


def test_long_absence_is_deterministic_without_llm(config, dao):
    dao.insert_evidence(
        make_evidence(presence=0.02, absence_minutes=12, study_minutes=0)
    )
    llm = ScriptedLLM([])
    result = make_agent(config, dao, llm).analyze()

    assert result["validation_status"] == "deterministic"
    assert result["analysis"]["learning_state"] == "absent"
    assert llm.calls == []


def test_agent_records_tool_calls(config, dao):
    seed_windows(dao, count=2)
    result = make_agent(config, dao, ScriptedLLM([valid_analysis()])).analyze()
    tools = {call["tool"] for call in result["tool_calls"]}
    assert {"get_visual_evidence", "statistics_query", "memory_query"} <= tools


def test_report_generation_with_consistent_numbers(config, dao):
    seed_windows(dao, count=3, hour=9, presence=0.9)

    def responder(system: str, user: str) -> str:
        assert "当日已分析状态按时长降序" in user
        return json.dumps(
            {
                "summary": "今日整体节奏稳定。",
                "highlights": ["上午状态较好"],
                "concerns": ["午后略有疲劳"],
                "suggestions": ["每 50 分钟休息 5 分钟"],
                "referenced_numbers": {},
            },
            ensure_ascii=False,
        )

    agent = make_agent(config, dao, ScriptedLLM(responder=responder))
    markdown = agent.report("today")

    assert "学习日报" in markdown
    assert "在岗达标窗口时长" in markdown
    assert "模板降级" not in markdown
    saved = dao.get_daily_summary("student_test", date.today())
    assert saved is not None
    assert "关键数据" in saved["report_md"]


def test_report_falls_back_on_inconsistent_numbers(config, dao):
    seed_windows(dao, count=2, hour=9)

    def responder(system: str, user: str) -> str:
        return json.dumps(
            {
                "summary": "今日有效学习 999 分钟。",
                "highlights": [],
                "concerns": [],
                "suggestions": [],
                "referenced_numbers": {"effective_study_minutes": 999},
            },
            ensure_ascii=False,
        )

    agent = make_agent(config, dao, ScriptedLLM(responder=responder))
    markdown = agent.report("today")

    assert "模板降级生成" in markdown
    assert "999" not in markdown


def test_open_question_uses_tools_and_answers(config, dao):
    seed_windows(dao, count=2, hour=14, eye_closed=0.3)
    router_reply = json.dumps(
        {
            "task_type": "open_question",
            "need_visual": True,
            "need_statistics": True,
            "need_history": True,
            "need_similar_events": False,
            "time_range": "today",
            "reason": "询问今天状态",
        },
        ensure_ascii=False,
    )
    llm = ScriptedLLM([router_reply, "你下午闭眼比例偏高，建议休息。"])
    answer = make_agent(config, dao, llm).ask("我今天下午状态怎么样？")

    assert "休息" in answer
    import sqlite3
    with sqlite3.connect(dao.db_path) as db:
        calls = json.loads(db.execute("SELECT tool_calls FROM agent_run").fetchone()[0])
    assert any(call["tool"] == "statistics_query" and call["ok"] for call in calls)


def test_ask_falls_back_when_model_is_silent(config, dao):
    seed_windows(dao, count=1)
    router = json.dumps({"task_type": "open_question", "need_visual": True,
                         "need_statistics": True, "need_history": False,
                         "need_similar_events": False, "time_range": "today",
                         "reason": "x"}, ensure_ascii=False)
    llm = ScriptedLLM([router, ""])
    answer = make_agent(config, dao, llm).ask("我今天学了多久？")
    assert answer

def test_question_time_range_is_resolved(config, dao):
    from datetime import date, timedelta as td

    from learning_agent.graph.nodes import AgentDeps, AgentNodes
    from learning_agent.tools.registry import build_registry

    nodes = AgentNodes(
        AgentDeps(config, dao, build_registry(dao, None, config), None, None)
    )

    start, end = nodes._resolve_question_range({"time_range": "yesterday"}, "我昨天下午为什么容易疲劳？")
    assert start.date() == date.today() - td(days=1)
    assert (start.hour, end.hour) == (12, 18)  # [12:00, 18:00)

    start, end = nodes._resolve_question_range({"time_range": "today"}, "今天上午学了多久")
    assert start.date() == date.today()
    assert (start.hour, end.hour) == (6, 12)

    # a 7-day window must not be narrowed by "下午"
    start, end = nodes._resolve_question_range({"time_range": "last_7_days"}, "最近一周下午状态")
    assert (end - start).days >= 6
