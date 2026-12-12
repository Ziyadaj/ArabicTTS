"""Pure-Python scoring: WER/CER, cosine similarity, bootstrap confidence intervals.

No torch or ASR imports here, so CI can test every number the benchmark reports.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from arabic_tts.data.text import normalize_arabic

_WS_RE = re.compile(r"\s+")


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Levenshtein distance (substitutions + deletions + insertions)."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def strip_punctuation(text: str) -> str:
    """Drop every Unicode punctuation/symbol character, then collapse spaces."""
    kept = (" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    return _WS_RE.sub(" ", "".join(kept)).strip()


def normalize_for_scoring(text: str, *, drop_punctuation: bool = False) -> str:
    """The repo's `normalize_arabic`, optionally followed by punctuation removal."""
    text = normalize_arabic(text or "")
    return strip_punctuation(text) if drop_punctuation else text


def wer(ref: str, hyp: str) -> float:
    """Word error rate of `hyp` against `ref` (both already normalised). Can exceed 1."""
    ref_words = ref.split()
    if not ref_words:
        raise ValueError("WER is undefined for an empty reference.")
    return edit_distance(ref_words, hyp.split()) / len(ref_words)


def cer(ref: str, hyp: str) -> float:
    """Character error rate over the normalised strings, spaces included."""
    if not ref:
        raise ValueError("CER is undefined for an empty reference.")
    return edit_distance(list(ref), list(hyp)) / len(ref)


@dataclass(frozen=True)
class TextScores:
    wer: float
    cer: float
    wer_nopunct: float
    cer_nopunct: float


def score_text(ref: str, hyp: str) -> TextScores:
    """Score an ASR hypothesis against reference text.

    `wer`/`cer`: `normalize_arabic` on both sides (as specified).
    `*_nopunct`: additionally strip punctuation on both sides, so Whisper's
    punctuation habits are not counted as word errors.
    """
    r, h = normalize_for_scoring(ref), normalize_for_scoring(hyp)
    rp = normalize_for_scoring(ref, drop_punctuation=True)
    hp = normalize_for_scoring(hyp, drop_punctuation=True)
    return TextScores(
        wer=wer(r, h), cer=cer(r, h), wer_nopunct=wer(rp, hp), cer_nopunct=cer(rp, hp)
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        raise ValueError("Cosine similarity undefined for a zero vector.")
    return float(np.dot(a, b) / denom)


@dataclass(frozen=True)
class MeanCI:
    mean: float
    lo: float
    hi: float
    n: int

    def fmt(self, digits: int = 3) -> str:
        return f"{self.mean:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> MeanCI:
    """Mean with a percentile bootstrap confidence interval.

    For a paired comparison pass the per-item differences (e.g. fine-tuned minus
    base on the same utterances); an interval that excludes 0 is a real effect
    at that confidence.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one value.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return MeanCI(mean=float(x.mean()), lo=float(lo), hi=float(hi), n=int(x.size))
