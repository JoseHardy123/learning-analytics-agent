import pytest

from learning_agent.schemas import (
    AnalysisResult,
    ExpressionDistribution,
    LearningState,
    Quality,
    VisualEvidence,
)

from .conftest import make_evidence


def test_expression_distribution_normalises():
    dist = ExpressionDistribution(neutral=2.0, sadness=2.0)
    assert pytest.approx(dist.neutral, abs=1e-6) == 0.5
    assert pytest.approx(dist.sadness, abs=1e-6) == 0.5
    label, confidence = dist.top1()
    assert label in ("neutral", "sadness")
    assert confidence == 0.5


def test_empty_distribution_is_safe():
    dist = ExpressionDistribution()
    assert dist.top1() == ("neutral", 0.0)
    assert dist.negative_mass() == 0.0


def test_evidence_quality_levels():
    high = make_evidence(presence=0.95)
    assert high.quality == Quality.HIGH

    medium = make_evidence(presence=0.5)
    medium.face_valid_ratio = 0.5
    medium.avg_face_confidence = 0.6
    assert medium.quality == Quality.MEDIUM

    low = make_evidence(presence=0.2)
    low.face_valid_ratio = 0.1
    low.avg_face_confidence = 0.2
    assert low.quality == Quality.LOW


def test_prompt_payload_shape():
    evidence = make_evidence()
    payload = evidence.prompt_payload()
    assert payload["window"]["seconds"] == 3600.0
    assert "expression_distribution" in payload
    assert set(payload["expression_distribution"]) == {
        "anger", "contempt", "disgust", "fear",
        "happiness", "neutral", "sadness", "surprise",
    }
    assert payload["evidence_quality"] in ("high", "medium", "low")


def test_visual_evidence_clamps_ratios():
    evidence = make_evidence()
    # field_validator only runs on construction, so re-validate explicitly
    rebuilt = VisualEvidence.model_validate(
        {**evidence.model_dump(), "presence_ratio": 1.8, "eye_closed_ratio": -0.2}
    )
    assert rebuilt.presence_ratio == 1.0
    assert rebuilt.eye_closed_ratio == 0.0


def test_analysis_result_rejects_bad_confidence():
    with pytest.raises(Exception):
        AnalysisResult(
            expression_state="neutral",
            expression_confidence=1.4,
            learning_state="normal",
            learning_state_confidence=0.5,
            evidence=["x"],
            suggestion="y",
        )


def test_learning_state_enum_values():
    assert LearningState("uncertain") is LearningState.UNCERTAIN
    assert {s.value for s in LearningState} == {
        "focused", "normal", "distracted", "fatigued", "absent", "uncertain"
    }