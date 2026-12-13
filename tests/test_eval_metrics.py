import numpy as np
import pytest

from arabic_tts.eval.metrics import (
    bootstrap_ci,
    cer,
    cosine_similarity,
    edit_distance,
    normalize_for_scoring,
    score_text,
    strip_punctuation,
    wer,
)


def test_edit_distance_basic():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a", "b"]) == 2
    assert edit_distance(["a"], []) == 1
    assert edit_distance(["a", "b"], ["a", "b"]) == 0


def test_wer_counts_sub_del_ins():
    assert wer("a b c d", "a x c d") == 0.25
    assert wer("a b c d", "a b") == 0.5
    assert wer("a b", "a b c d") == 1.0  # insertions can push WER past 1
    with pytest.raises(ValueError):
        wer("", "a")


def test_cer_includes_spaces():
    assert cer("ab cd", "ab cd") == 0.0
    assert cer("ab cd", "abcd") == pytest.approx(1 / 5)


def test_normalize_for_scoring_uses_repo_normalizer():
    # Tashkeel stripped and Arabic comma mapped to ASCII, as normalize_arabic does.
    assert normalize_for_scoring("كِتَابٌ، جديد") == "كتاب, جديد"
    assert normalize_for_scoring("كِتَابٌ، جديد", sada=True) == "كتاب جديد"


def test_sada_normalisation_unifies_alef_only():
    assert normalize_for_scoring("أنا إلى آخر مكتبة", sada=True) == "انا الى اخر مكتبة"


def test_strip_punctuation_handles_arabic_and_ascii():
    assert strip_punctuation("مرحبا! كيف الحال؟ «تمام».") == "مرحبا كيف الحال تمام"


def test_score_text_identical_after_normalisation():
    s = score_text("مَرْحَبًا بِكُم", "مرحبا بكم")
    assert s.wer == 0 and s.cer == 0


def test_score_text_sada_variant_is_separate():
    # SADA reference text: no hamza on alef, no punctuation. Whisper adds both.
    s = score_text("انا بخير شكرا", "أنا بخير، شكراً.")
    assert s.wer == 1.0  # "أنا", "بخير," and "شكرا." all differ as tokens
    assert s.wer_sadanorm == 0.0
    assert s.cer_sadanorm == 0.0


def test_cosine_similarity():
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 3.0])) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(2), np.ones(2))


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    rng = np.random.default_rng(1)
    x = rng.normal(0.3, 0.1, size=200)
    a = bootstrap_ci(x, seed=7)
    b = bootstrap_ci(x, seed=7)
    assert a == b
    assert a.lo < a.mean < a.hi
    assert a.n == 200
    # ~ mean ± 1.96 * sd / sqrt(n)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    assert a.hi - a.lo == pytest.approx(2 * half, rel=0.15)


def test_bootstrap_ci_constant_values():
    ci = bootstrap_ci([0.5, 0.5, 0.5])
    assert (ci.mean, ci.lo, ci.hi) == (0.5, 0.5, 0.5)


def test_bootstrap_ci_empty():
    with pytest.raises(ValueError):
        bootstrap_ci([])
