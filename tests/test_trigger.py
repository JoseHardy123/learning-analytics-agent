from datetime import date, datetime, time, timedelta

from learning_agent.trigger.trigger_manager import TriggerManager

from .conftest import make_evidence


def test_first_window_triggers_periodic(config, dao):
    trigger = TriggerManager(config, dao, "student_test")
    decision = trigger.evaluate(make_evidence())
    assert decision.should
    assert decision.reason == "periodic"


def test_cooldown_blocks_repeat(config, dao):
    trigger = TriggerManager(config, dao, "student_test")
    now = datetime.combine(date.today(), time(10, 0))
    first = trigger.evaluate(make_evidence(), now=now)
    assert first.should

    second = trigger.evaluate(make_evidence(), now=now + timedelta(minutes=1))
    assert not second.should
    assert second.reason == "cooldown"


def test_presence_change_triggers(config, dao):
    trigger = TriggerManager(config, dao, "student_test")
    base = datetime.combine(date.today(), time(10, 0))
    trigger.evaluate(make_evidence(presence=0.95), now=base)

    later = base + timedelta(minutes=20)
    decision = trigger.evaluate(make_evidence(presence=0.05), now=later)
    assert decision.should
    assert decision.reason == "presence_change"


def test_eye_closure_spike_vs_baseline(config, dao):
    today = date.today()
    for offset, value in ((1, 0.08), (2, 0.10), (3, 0.12), (4, 0.09)):
        start = datetime.combine(today - timedelta(days=offset), time(15, 0))
        dao.insert_evidence(make_evidence(start=start, eye_closed=value, presence=0.95))

    trigger = TriggerManager(config, dao, "student_test")
    now = datetime.combine(today, time(15, 0))
    decision = trigger.evaluate(make_evidence(eye_closed=0.55), now=now)
    assert decision.should
    assert decision.reason == "eye_closure_spike"


def test_long_study_triggers(config, dao):
    trigger = TriggerManager(config, dao, "student_test")
    now = datetime.combine(date.today(), time(12, 0))
    trigger.evaluate(make_evidence(study_minutes=10), now=now - timedelta(minutes=30))

    decision = trigger.evaluate(make_evidence(study_minutes=100), now=now)
    assert decision.should
    assert decision.reason in ("long_study", "periodic")


def test_no_trigger_within_window(config, dao):
    trigger = TriggerManager(config, dao, "student_test")
    now = datetime.combine(date.today(), time(10, 0))
    trigger.evaluate(make_evidence(), now=now)
    trigger.last_analysis_ts = now

    decision = trigger.evaluate(make_evidence(), now=now + timedelta(minutes=6))
    assert not decision.should
    assert decision.reason == "no_change"