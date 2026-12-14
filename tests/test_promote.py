from src.models.promote import should_promote


def test_rejects_below_quality_gate():
    promote, reason = should_promote(0.80, None, min_f1=0.85, require_improvement=True)
    assert not promote
    assert "quality gate" in reason


def test_promotes_first_model_that_passes_gate():
    promote, _ = should_promote(0.90, None, min_f1=0.85, require_improvement=True)
    assert promote


def test_rejects_challenger_that_does_not_beat_champion():
    promote, _ = should_promote(0.90, 0.91, min_f1=0.85, require_improvement=True)
    assert not promote


def test_rejects_equal_score():
    # retraining on the same data with the same seed gives the same score:
    # no reason to churn the production model
    promote, _ = should_promote(0.91, 0.91, min_f1=0.85, require_improvement=True)
    assert not promote


def test_promotes_better_challenger():
    promote, _ = should_promote(0.93, 0.91, min_f1=0.85, require_improvement=True)
    assert promote


def test_improvement_not_required():
    promote, _ = should_promote(0.88, 0.91, min_f1=0.85, require_improvement=False)
    assert promote
