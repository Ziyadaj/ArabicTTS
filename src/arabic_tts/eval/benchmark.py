"""Base vs fine-tuned XTTS v2 on the speaker-disjoint hold-out set.

For every hold-out utterance and every system:
  1. synthesise the utterance text, conditioned on a *different* clip of the
     same speaker (`ref_wav`), with a fixed per-utterance seed;
  2. transcribe the output with Whisper and score WER/CER against the text;
  3. embed reference and output with an independent speaker encoder → cosine;
  4. record real-time factor (synthesis wall time / output audio duration).
The original recordings go through steps 2–3 as the `ground_truth` system: the
ASR ceiling for WER and the natural same-speaker similarity for SIM.

Models are injected as factories so the whole loop is testable without a GPU.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from arabic_tts.data.holdout import HoldoutItem, read_holdout
from arabic_tts.eval.metrics import MeanCI, bootstrap_ci, cosine_similarity, score_text

logger = logging.getLogger(__name__)

GROUND_TRUTH = "ground_truth"
TEXT_METRICS = ("wer", "cer", "wer_sadanorm", "cer_sadanorm")
METRICS = (*TEXT_METRICS, "speaker_sim", "rtf", "rtf_decode")
LOWER_IS_BETTER = {"wer", "cer", "wer_sadanorm", "cer_sadanorm", "rtf", "rtf_decode"}


@dataclass(frozen=True)
class SynthResult:
    wav: np.ndarray
    sample_rate: int
    conditioning_seconds: float
    inference_seconds: float


class Synthesizer(Protocol):
    def synth(self, text: str, ref_wav: Path, seed: int) -> SynthResult: ...

    def close(self) -> None: ...


class Transcriber(Protocol):
    def transcribe(self, paths: list[Path]) -> list[str]: ...

    def close(self) -> None: ...


class Embedder(Protocol):
    def embed(self, paths: list[Path]) -> np.ndarray: ...

    def close(self) -> None: ...


@dataclass
class UtteranceResult:
    system: str
    id: str
    speaker: str
    text: str
    wav: str
    hypothesis: str = ""
    wer: float = float("nan")
    cer: float = float("nan")
    wer_sadanorm: float = float("nan")
    cer_sadanorm: float = float("nan")
    speaker_sim: float = float("nan")
    audio_seconds: float = float("nan")
    conditioning_seconds: float = float("nan")
    decode_seconds: float = float("nan")
    rtf: float = float("nan")
    rtf_decode: float = float("nan")


def _write_wav(path: Path, wav: np.ndarray, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def synthesize_system(
    name: str,
    synth: Synthesizer,
    items: Sequence[HoldoutItem],
    *,
    holdout_dir: Path,
    out_dir: Path,
    seed: int = 0,
    warmup: int = 2,
    write_wav: Callable[[Path, np.ndarray, int], None] = _write_wav,
) -> list[UtteranceResult]:
    """Synthesize every item with one system. Warm-up runs are not timed or kept."""
    for it in items[:warmup]:
        synth.synth(it.text, holdout_dir / it.ref_wav, seed)
    results: list[UtteranceResult] = []
    for i, it in enumerate(items):
        res = synth.synth(it.text, holdout_dir / it.ref_wav, seed + i)
        audio_s = len(res.wav) / res.sample_rate
        total = res.conditioning_seconds + res.inference_seconds
        wav_path = out_dir / name / f"{it.id}.wav"
        write_wav(wav_path, res.wav, res.sample_rate)
        results.append(
            UtteranceResult(
                system=name,
                id=it.id,
                speaker=it.speaker,
                text=it.text,
                wav=str(wav_path),
                audio_seconds=audio_s,
                conditioning_seconds=res.conditioning_seconds,
                decode_seconds=res.inference_seconds,
                rtf=total / audio_s if audio_s > 0 else float("nan"),
                rtf_decode=res.inference_seconds / audio_s if audio_s > 0 else float("nan"),
            )
        )
        logger.info("[%s] %d/%d %s rtf=%.3f", name, i + 1, len(items), it.id, results[-1].rtf)
    return results


def ground_truth_results(items: Sequence[HoldoutItem], holdout_dir: Path) -> list[UtteranceResult]:
    return [
        UtteranceResult(
            system=GROUND_TRUTH,
            id=it.id,
            speaker=it.speaker,
            text=it.text,
            wav=str(holdout_dir / it.target_wav),
            audio_seconds=it.target_seconds,
        )
        for it in items
    ]


def score_asr(results: list[UtteranceResult], transcriber: Transcriber) -> None:
    hyps = transcriber.transcribe([Path(r.wav) for r in results])
    for r, hyp in zip(results, hyps, strict=True):
        r.hypothesis = hyp
        s = score_text(r.text, hyp)
        r.wer, r.cer, r.wer_sadanorm, r.cer_sadanorm = s.wer, s.cer, s.wer_sadanorm, s.cer_sadanorm


def score_speaker(
    results: list[UtteranceResult],
    items: Sequence[HoldoutItem],
    holdout_dir: Path,
    embedder: Embedder,
) -> None:
    ref_by_id = {it.id: holdout_dir / it.ref_wav for it in items}
    unique_refs = sorted(set(ref_by_id.values()))
    ref_emb = dict(zip(unique_refs, embedder.embed(unique_refs), strict=True))
    out_emb = embedder.embed([Path(r.wav) for r in results])
    for r, emb in zip(results, out_emb, strict=True):
        r.speaker_sim = cosine_similarity(ref_emb[ref_by_id[r.id]], emb)


def summarize(results: Sequence[UtteranceResult], *, seed: int = 0) -> dict:
    """Per-system mean + 95% bootstrap CI, and paired deltas between systems."""
    systems = list(dict.fromkeys(r.system for r in results))
    by_sys: dict[str, dict[str, UtteranceResult]] = {s: {} for s in systems}
    for r in results:
        by_sys[r.system][r.id] = r

    def ci(values: list[float]) -> dict | None:
        vals = [v for v in values if not np.isnan(v)]
        return asdict(bootstrap_ci(vals, seed=seed)) if vals else None

    summary: dict = {"systems": {}, "paired": {}}
    for s in systems:
        rows = list(by_sys[s].values())
        summary["systems"][s] = {
            "n": len(rows),
            **{m: ci([getattr(r, m) for r in rows]) for m in METRICS},
        }

    synth_systems = [s for s in systems if s != GROUND_TRUTH]
    if len(synth_systems) >= 2:
        a, b = synth_systems[0], synth_systems[1]
        common = sorted(set(by_sys[a]) & set(by_sys[b]))
        key = f"{b}_minus_{a}"
        summary["paired"][key] = {
            m: ci([getattr(by_sys[b][i], m) - getattr(by_sys[a][i], m) for i in common])
            for m in METRICS
        }
        summary["paired"][key]["n"] = len(common)
    return summary


def verdict(delta: dict | None, metric: str) -> str:
    """Plain-language call from a paired-difference CI (b minus a)."""
    if delta is None:
        return "not measured"
    lo, hi = delta["lo"], delta["hi"]
    if lo <= 0 <= hi:
        return "no significant difference"
    improved = hi < 0 if metric in LOWER_IS_BETTER else lo > 0
    return "fine-tuned better" if improved else "fine-tuned worse"


def render_markdown(summary: dict) -> str:
    def cell(v: dict | None) -> str:
        return "not measured" if v is None else MeanCI(**v).fmt()

    head = "| system | n | " + " | ".join(METRICS) + " |"
    lines = [head, "|" + "---|" * (len(METRICS) + 2)]
    for s, row in summary["systems"].items():
        lines.append(f"| {s} | {row['n']} | " + " | ".join(cell(row[m]) for m in METRICS) + " |")
    for key, row in summary["paired"].items():
        lines += ["", f"Paired difference ({key}, n={row['n']}), mean [95% CI]:", ""]
        lines.append("| metric | delta | verdict |")
        lines.append("|---|---|---|")
        for m in METRICS:
            lines.append(f"| {m} | {cell(row[m])} | {verdict(row[m], m)} |")
    return "\n".join(lines) + "\n"


def write_results(results: Sequence[UtteranceResult], summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(results[0]).keys())
    with (out_dir / "per_utterance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")


def run_benchmark(
    holdout_csv: Path,
    out_dir: Path,
    *,
    systems: dict[str, Callable[[], Synthesizer]],
    transcriber: Callable[[], Transcriber],
    embedder: Callable[[], Embedder],
    seed: int = 0,
    limit: int | None = None,
    warmup: int = 2,
    write_wav: Callable[[Path, np.ndarray, int], None] = _write_wav,
) -> dict:
    """Run the full benchmark. `systems` maps name → factory, loaded one at a time."""
    holdout_dir = holdout_csv.parent
    items = read_holdout(holdout_csv)[:limit]
    if not items:
        raise ValueError(f"No hold-out items in {holdout_csv}")

    results = ground_truth_results(items, holdout_dir)
    for name, factory in systems.items():
        synth = factory()
        try:
            results += synthesize_system(
                name,
                synth,
                items,
                holdout_dir=holdout_dir,
                out_dir=out_dir / "wavs",
                seed=seed,
                warmup=warmup,
                write_wav=write_wav,
            )
        finally:
            synth.close()

    asr = transcriber()
    try:
        score_asr(results, asr)
    finally:
        asr.close()

    enc = embedder()
    try:
        score_speaker(results, items, holdout_dir, enc)
    finally:
        enc.close()

    summary = summarize(results, seed=seed)
    summary["config"] = {"holdout": str(holdout_csv), "n_items": len(items), "seed": seed}
    write_results(results, summary, out_dir)
    return summary
