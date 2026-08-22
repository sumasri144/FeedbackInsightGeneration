import pandas as pd
import pytest

from nlp_engine import NLPEngine


def _row(rating, label, score, is_intense=False, is_shouting=False):
    return pd.Series({
        "Rating": rating,
        "sentiment_label": label,
        "sentiment_score": score,
        "is_intense": is_intense,
        "is_shouting": is_shouting,
    })


def test_consistent_positive_uses_sentiment_score():
    row = _row(5, "positive", 0.9)
    assert NLPEngine.calculate_consistency(row) == 0.9


def test_consistent_negative_uses_sentiment_score():
    row = _row(1, "negative", 0.8)
    assert NLPEngine.calculate_consistency(row) == 0.8


def test_total_conflict_five_star_negative_is_penalized():
    row = _row(5, "negative", 0.9)
    assert NLPEngine.calculate_consistency(row) == pytest.approx(0.1)


def test_total_conflict_one_star_positive_is_penalized():
    row = _row(1, "positive", 0.9)
    assert NLPEngine.calculate_consistency(row) == pytest.approx(0.1)


def test_intense_conflict_is_pushed_lower_than_plain_conflict():
    plain = _row(5, "negative", 0.9, is_intense=False)
    intense = _row(5, "negative", 0.9, is_intense=True)
    assert NLPEngine.calculate_consistency(intense) < NLPEngine.calculate_consistency(plain)


def test_mild_mismatch_defaults_to_neutral_score():
    # Rating=3 (neither >=4 nor <=2) never hits the agreement/conflict branches.
    row = _row(3, "neutral", 0.5)
    assert NLPEngine.calculate_consistency(row) == 0.5


def test_moderate_conflict_four_star_negative_scores_below_neutral():
    row = _row(4, "negative", 0.9)
    assert NLPEngine.calculate_consistency(row) == pytest.approx(0.23)


def test_moderate_conflict_two_star_positive_scores_below_neutral():
    row = _row(2, "positive", 0.9)
    assert NLPEngine.calculate_consistency(row) == pytest.approx(0.23)


def test_moderate_conflict_is_less_severe_than_total_conflict():
    moderate = _row(4, "negative", 0.9)
    total = _row(5, "negative", 0.9)
    assert NLPEngine.calculate_consistency(moderate) > NLPEngine.calculate_consistency(total)


def test_consistency_score_never_negative():
    row = _row(5, "negative", 0.99, is_intense=True)
    assert NLPEngine.calculate_consistency(row) >= 0.0


def test_find_anomalies_flags_high_rating_negative_sentiment():
    df = pd.DataFrame([
        {"Rating": 5, "sentiment_label": "negative", "full_text": "looks nice but falls apart"},
        {"Rating": 5, "sentiment_label": "positive", "full_text": "loved it"},
        {"Rating": 1, "sentiment_label": "positive", "full_text": "surprisingly great"},
        {"Rating": 1, "sentiment_label": "negative", "full_text": "terrible"},
    ])
    anomalies = NLPEngine.find_anomalies(df)
    assert len(anomalies) == 2
    assert set(anomalies["full_text"]) == {"looks nice but falls apart", "surprisingly great"}
