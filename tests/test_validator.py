import json

from learning_agent.validation.schema_validator import (
    SchemaValidator,
    check_referenced_numbers,
    untraceable_numbers,
    validate_report_payload,
)

from .conftest import valid_analysis

ALLOWED = [
    "visual.eye_closed_ratio",
    "visual.continuous_study_minutes",
    "visual.presence_ratio",
    "statistics.metrics.eye_closed_ratio",
]


def payload(**overrides):
    base = {
        "visual_evidence": {
            "presence_ratio": 0.95,
            "evidence_quality": "high",
            "eye_closed_ratio": 0.4,
            "continuous_study_minutes": 95,
        }
    }
    base["visual_evidence"].update(overrides)
    return base


def test_valid_output_passes():
    outcome = SchemaValidator(ALLOWED).validate(valid_analysis(), payload())
    assert outcome.status == "passed"
    assert outcome.parsed.learning_state.value == "fatigued"


def test_invalid_json_retries():
    outcome = SchemaValidator(ALLOWED).validate("抱歉，我无法回答", payload())
    assert outcome.status == "retry"
    assert "JSON" in outcome.errors[0]


def test_bad_enum_retries():
    # "tired" is coerced to fatigued; a genuinely unknown label must still fail.
    raw = valid_analysis(learning_state="dancing")
    outcome = SchemaValidator(ALLOWED).validate(raw, payload())
    assert outcome.status == "retry"
    assert any("learning_state" in err for err in outcome.errors)


def test_confidence_out_of_range_is_clamped():
    raw = valid_analysis(learning_state_confidence=1.5)
    outcome = SchemaValidator(ALLOWED).validate(raw, payload())
    assert outcome.status == "passed"
    assert outcome.parsed.learning_state_confidence == 1.0


def test_unknown_evidence_ref_retries():
    raw = valid_analysis(evidence_refs=["visual.made_up_metric"])
    outcome = SchemaValidator(ALLOWED).validate(raw, payload())
    assert outcome.status == "retry"
    assert "不存在" in outcome.errors[0]


def test_absent_with_high_presence_is_contradiction():
    raw = valid_analysis(learning_state="absent", evidence_refs=["visual.presence_ratio"])
    outcome = SchemaValidator(ALLOWED).validate(raw, payload(presence_ratio=0.9))
    assert outcome.status == "retry"
    assert "absent" in outcome.errors[0]


def test_low_quality_forces_uncertain():
    raw = valid_analysis()
    outcome = SchemaValidator(ALLOWED).validate(
        raw, payload(presence_ratio=0.2, evidence_quality="low")
    )
    assert outcome.status == "retry"
    assert "uncertain" in outcome.errors[0]


def test_json_with_fence_is_repaired():
    raw = "```json\n" + valid_analysis() + "\n```"
    outcome = SchemaValidator(ALLOWED).validate(raw, payload())
    assert outcome.status == "passed"


def test_referenced_numbers_must_match_stats():
    stats = {"effective_study_minutes": 120.0, "state_minutes": {"focused": 60.0}}
    assert check_referenced_numbers({"effective_study_minutes": 120}, stats) == []
    errors = check_referenced_numbers({"effective_study_minutes": 999}, stats)
    assert errors and "不一致" in errors[0]
    errors = check_referenced_numbers({"nope": 1}, stats)
    assert errors and "不在统计数据中" in errors[0]


def test_untraceable_numbers_flags_invented_values():
    stats = {"effective_study_minutes": 120.0}
    assert untraceable_numbers(["有效学习 120 分钟"], stats, {}) == []
    assert "888" in untraceable_numbers(["学习了 888 分钟"], stats, {})


def test_report_payload_validation():
    stats = {"effective_study_minutes": 120.0, "absence_minutes": 30.0}
    good = {
        "summary": "今日有效学习 120 分钟，离岗 30 分钟。",
        "highlights": ["节奏稳定"],
        "concerns": [],
        "suggestions": ["每 50 分钟休息"],
        "referenced_numbers": {"effective_study_minutes": 120, "absence_minutes": 30},
    }
    assert validate_report_payload(good, stats) == []

    bad = json.loads(json.dumps(good))
    bad["summary"] = "今日有效学习 999 分钟。"
    bad["referenced_numbers"]["effective_study_minutes"] = 999
    errors = validate_report_payload(bad, stats)
    assert any("不一致" in err for err in errors)
    assert any("无法追溯" in err for err in errors)

def test_date_in_summary_is_not_treated_as_data():
    stats = {"effective_study_minutes": 120.0}
    text = "2026-12-15 的学习报告：有效学习 120 分钟，覆盖 2026年12月15日 与 15:30 时段。"
    assert untraceable_numbers([text], stats, {}) == []


def test_high_eye_and_head_blocks_focused():
    raw = valid_analysis(learning_state="focused", learning_state_confidence=0.8)
    outcome = SchemaValidator(ALLOWED).validate(
        raw, payload(eye_closed_ratio=0.32, head_down_ratio=0.58)
    )
    assert outcome.status == "retry"
    assert "fatigued" in outcome.errors[0]


def test_small_baseline_zscore_suppresses_conflict():
    raw = valid_analysis(learning_state="focused", learning_state_confidence=0.8)
    stats = {
        "baseline_comparison": {
            "metric_comparison": {
                "eye_closed_ratio": {"zscore": 0.2},
                "head_down_ratio": {"zscore": 0.3},
            }
        }
    }
    data = payload(eye_closed_ratio=0.32, head_down_ratio=0.58)
    data["statistics"] = stats
    outcome = SchemaValidator(ALLOWED).validate(raw, data)
    assert outcome.status == "passed"


def test_branch_node_ref_is_accepted():
    allowed = [
        "statistics.baseline.metrics.eye_closed_ratio.mean",
        "statistics.baseline.metrics.eye_closed_ratio.std",
    ]
    raw = valid_analysis(evidence_refs=["statistics.baseline.metrics.eye_closed_ratio"])
    outcome = SchemaValidator(allowed).validate(raw, payload())
    assert outcome.status == "passed"


def test_near_miss_enum_values_are_coerced():
    from learning_agent.validation.schema_validator import normalise_analysis_payload

    payload_in = {
        "learning_state": "tired",
        "expression_state": "neutral_positive",
        "learning_state_confidence": 1.4,
        "expression_confidence": "0.6",
        "evidence": "闭眼比例升高",
        "evidence_refs": ["visual.eye_closed_ratio"],
        "suggestion": "休息",
    }
    out = normalise_analysis_payload(payload_in)
    assert out["learning_state"] == "fatigued"
    assert out["expression_state"] == "positive"
    assert out["learning_state_confidence"] == 1.0
    assert out["expression_confidence"] == 0.6
    assert out["evidence"] == ["闭眼比例升高"]


def test_unknown_expression_value_falls_back_to_uncertain():
    from learning_agent.validation.schema_validator import _coerce_expression_state

    assert _coerce_expression_state("neutral_negative_expression") == "neutral_negative"
    assert _coerce_expression_state("weird") == "uncertain"
    assert _coerce_expression_state("sad") == "negative"


def test_validator_accepts_coerced_output():
    raw = valid_analysis(
        expression_state="neutral_positive",
        learning_state="tired",
        learning_state_confidence=1.2,
        evidence_refs=["visual.eye_closed_ratio"],
    )
    outcome = SchemaValidator(ALLOWED).validate(raw, payload())
    assert outcome.status == "passed"
    assert outcome.parsed.learning_state.value == "fatigued"
