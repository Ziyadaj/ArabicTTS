"""End-to-end benchmark loop with fake models: no GPU, no dataset."""

import json
from pathlib import Path

import numpy as np
import pytest

from arabic_tts.data.holdout import HoldoutItem, write_holdout
from arabic_tts.eval.benchmark import (
    GROUND_TRUTH,
    SynthResult,
    UtteranceResult,
    run_benchmark,
    summarize,
    verdict,
)

SR = 24000


class FakeSynth:
    def __init__(self, seconds: float, cond_s: float, dec_s: float) -> None:
        self.seconds, self.cond_s, self.dec_s = seconds, cond_s, dec_s
        self.calls: list[tuple[str, Path, int]] = []
        self.closed = False

    def synth(self, text: str, ref_wav: Path, seed: int) -> SynthResult:
        self.calls.append((text, ref_wav, seed))
        return SynthResult(
            np.zeros(int(self.seconds * SR), np.float32), SR, self.cond_s, self.dec_s
        )

    def close(self) -> None:
        self.closed = True


class FakeASR:
    """Perfect on ground truth and 'ft', drops the last word for 'base'."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts

    def transcribe(self, paths: list[Path]) -> list[str]:
        out = []
        for p in paths:
            text = self.texts[p.stem]
            out.append(" ".join(text.split()[:-1]) if p.parent.name == "base" else text)
        return out

    def close(self) -> None:
        pass


class FakeEmbedder:
    """Refs → e0; base outputs → orthogonal-ish; ft and originals → close to ref."""

    def embed(self, paths: list[Path]) -> np.ndarray:
        vecs = []
        for p in paths:
            if p.parent.name == "base":
                vecs.append([0.6, 0.8])
            else:
                vecs.append([1.0, 0.0])
        return np.array(vecs)

    def close(self) -> None:
        pass


@pytest.fixture
def holdout(tmp_path: Path) -> tuple[Path, list[HoldoutItem]]:
    items = [
        HoldoutItem(
            f"u{i}", f"كلمة اولى ثانية {i}", "spk", f"wavs/u{i}.wav", "wavs/ref.wav", 2.0, 8.0
        )
        for i in range(6)
    ]
    return write_holdout(items, tmp_path / "holdout"), items


def test_run_benchmark_end_to_end(tmp_path: Path, holdout):
    csv_path, items = holdout
    base = FakeSynth(seconds=2.0, cond_s=0.2, dec_s=1.0)
    ft = FakeSynth(seconds=2.0, cond_s=0.2, dec_s=0.8)
    written: list[Path] = []
    texts = {it.id: it.text for it in items}

    summary = run_benchmark(
        csv_path,
        tmp_path / "bench",
        systems={"base": lambda: base, "finetuned": lambda: ft},
        transcriber=lambda: FakeASR(texts),
        embedder=FakeEmbedder,
        warmup=1,
        write_wav=lambda p, w, sr: written.append(p),
    )

    # Every item synthesised with its own ref, same seed sequence for both systems.
    assert [c[2] for c in base.calls[1:]] == [c[2] for c in ft.calls[1:]] == list(range(6))
    assert all(c[1].name == "ref.wav" for c in base.calls)
    assert base.closed and ft.closed
    assert len(written) == 12  # warm-up output is discarded

    gt = summary["systems"][GROUND_TRUTH]
    assert gt["wer"]["mean"] == 0.0
    assert gt["rtf"] is None  # nothing synthesised for the originals
    assert summary["systems"]["base"]["wer"]["mean"] == pytest.approx(0.25)
    assert summary["systems"]["finetuned"]["wer"]["mean"] == 0.0
    assert summary["systems"]["base"]["rtf"]["mean"] == pytest.approx(0.6)
    assert summary["systems"]["finetuned"]["rtf_decode"]["mean"] == pytest.approx(0.4)
    assert summary["systems"]["base"]["speaker_sim"]["mean"] == pytest.approx(0.6)

    paired = summary["paired"]["finetuned_minus_base"]
    assert paired["n"] == 6
    assert paired["wer"]["mean"] == pytest.approx(-0.25)
    assert verdict(paired["wer"], "wer") == "fine-tuned better"
    assert verdict(paired["speaker_sim"], "speaker_sim") == "fine-tuned better"

    out = tmp_path / "bench"
    assert json.loads((out / "summary.json").read_text())["config"]["n_items"] == 6
    assert "finetuned_minus_base" in (out / "summary.md").read_text()
    assert len((out / "per_utterance.csv").read_text().splitlines()) == 1 + 18


def test_run_benchmark_limit(tmp_path: Path, holdout):
    csv_path, items = holdout
    s = FakeSynth(1.0, 0.1, 0.1)
    summary = run_benchmark(
        csv_path,
        tmp_path / "b",
        systems={"base": lambda: s},
        transcriber=lambda: FakeASR({it.id: it.text for it in items}),
        embedder=FakeEmbedder,
        limit=2,
        warmup=0,
        write_wav=lambda p, w, sr: None,
    )
    assert summary["systems"]["base"]["n"] == 2
    assert summary["paired"] == {}


def test_verdict_directions():
    assert verdict({"lo": -0.1, "hi": 0.1}, "wer") == "no significant difference"
    assert verdict({"lo": 0.01, "hi": 0.1}, "wer") == "fine-tuned worse"
    assert verdict({"lo": -0.1, "hi": -0.01}, "speaker_sim") == "fine-tuned worse"
    assert verdict(None, "wer") == "not measured"


def test_summarize_skips_nan():
    rows = [
        UtteranceResult("base", "a", "s", "t", "a.wav", wer=0.5),
        UtteranceResult("base", "b", "s", "t", "b.wav", wer=float("nan")),
    ]
    s = summarize(rows)
    assert s["systems"]["base"]["wer"]["n"] == 1
