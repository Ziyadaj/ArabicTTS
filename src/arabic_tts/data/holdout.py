"""Speaker-disjoint hold-out (benchmark) set.

The benchmark must use speakers the model never saw: not in the training
manifest and not in the trainer's eval manifest. Each selected speaker also
needs a *second* utterance to use as the voice reference, so the reference is
never the target itself.

Output (`holdout.csv`, pipe-delimited, with header):
`id|text|speaker|target_wav|ref_wav|target_seconds|ref_seconds`, paths relative
to the hold-out directory.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from arabic_tts.config import XTTS_SAMPLE_RATE
from arabic_tts.data.sada import (
    LoadAudio,
    SaveAudio,
    build_manifest,
    filter_quality,
    filter_segments,
    load_sada_csv,
)

logger = logging.getLogger(__name__)

HOLDOUT_FILENAME = "holdout.csv"
HOLDOUT_COLUMNS = (
    "id",
    "text",
    "speaker",
    "target_wav",
    "ref_wav",
    "target_seconds",
    "ref_seconds",
)
KEY_SEP = "::"


@dataclass(frozen=True)
class HoldoutItem:
    id: str
    text: str
    speaker: str
    target_wav: str
    ref_wav: str
    target_seconds: float
    ref_seconds: float


def speaker_keys(df: pd.DataFrame, key_columns: Sequence[str] = ("Speaker",)) -> pd.Series:
    """Speaker identity per row. Several columns are joined, e.g. `ShowName::Speaker`.

    SADA speaker labels may only be unique within a show; pass more columns to
    scope them. Must match the key used when the training manifest was written.
    """
    missing = [c for c in key_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Speaker key columns not in CSV: {missing}")
    keys = df[list(key_columns)].astype(str)
    return keys.agg(KEY_SEP.join, axis=1) if len(key_columns) > 1 else keys.iloc[:, 0]


def read_manifest_speakers(paths: Iterable[Path]) -> set[str]:
    """Speakers (3rd column) of one or more `wav|text|speaker` manifests."""
    speakers: set[str] = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="|"):
                if len(row) >= 3:
                    speakers.add(row[2])
    return speakers


def _durations(df: pd.DataFrame) -> pd.Series:
    return df["SegmentEnd"].astype(float) - df["SegmentStart"].astype(float)


def select_holdout(
    df: pd.DataFrame,
    *,
    exclude_speakers: set[str],
    n_utterances: int = 100,
    seed: int = 0,
    speaker_column: str = "_speaker_key",
) -> pd.DataFrame:
    """Pick `n_utterances` targets from speakers not in `exclude_speakers`.

    `df` must carry a `speaker_column`. For each eligible speaker (>= 2
    utterances) the longest utterance becomes that speaker's reference; the
    targets are drawn from the rest, round-robin across speakers so the set is
    spread over as many voices as possible. Returns one row per target with
    the target's columns plus `ref_index` (index label of the reference row).
    Raises ValueError if fewer than `n_utterances` targets are available.
    """
    if df.empty:
        raise ValueError("No rows to select a hold-out set from.")
    df = df.assign(_dur=_durations(df))
    eligible = df[~df[speaker_column].isin(exclude_speakers)]
    counts = eligible[speaker_column].value_counts()
    speakers = sorted(counts[counts >= 2].index)

    rng = np.random.default_rng(seed)
    rng.shuffle(speakers)

    refs: dict[str, object] = {}
    pools: dict[str, list[object]] = {}
    for spk in speakers:
        group = eligible[eligible[speaker_column] == spk]
        # Stable choice: longest clip, ties broken by index order.
        ref_label = group["_dur"].idxmax()
        refs[spk] = ref_label
        rest = [i for i in group.index if i != ref_label]
        rng.shuffle(rest)
        pools[spk] = rest

    available = sum(len(p) for p in pools.values())
    if available < n_utterances:
        raise ValueError(
            f"Only {available} hold-out targets available from {len(speakers)} unseen "
            f"speakers; asked for {n_utterances}."
        )

    picked: list[tuple[object, object]] = []
    while len(picked) < n_utterances:
        for spk in speakers:
            if pools[spk] and len(picked) < n_utterances:
                picked.append((pools[spk].pop(), refs[spk]))

    out = df.loc[[t for t, _ in picked]].copy()
    out["ref_index"] = [r for _, r in picked]
    logger.info(
        "Hold-out: %d targets from %d speakers (%d eligible unseen speakers, %d excluded)",
        len(out),
        out[speaker_column].nunique(),
        len(speakers),
        len(exclude_speakers),
    )
    return out.drop(columns="_dur")


def write_holdout(items: Iterable[HoldoutItem], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / HOLDOUT_FILENAME
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="|", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(HOLDOUT_COLUMNS)
        for it in items:
            writer.writerow(
                [
                    it.id,
                    it.text,
                    it.speaker,
                    it.target_wav,
                    it.ref_wav,
                    f"{it.target_seconds:.3f}",
                    f"{it.ref_seconds:.3f}",
                ]
            )
    return path


def read_holdout(path: Path) -> list[HoldoutItem]:
    with Path(path).open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="|")
        return [
            HoldoutItem(
                id=r["id"],
                text=r["text"],
                speaker=r["speaker"],
                target_wav=r["target_wav"],
                ref_wav=r["ref_wav"],
                target_seconds=float(r["target_seconds"]),
                ref_seconds=float(r["ref_seconds"]),
            )
            for r in reader
        ]


def prepare_holdout(
    csv_path: Path,
    *,
    source_audio_dir: Path,
    out_dir: Path,
    exclude_manifests: Sequence[Path],
    n_utterances: int = 100,
    dialect: str = "Najdi",
    environments: tuple[str, ...] | None = ("Clean",),
    genders: tuple[str, ...] | None = ("male", "female"),
    speaker_key_columns: Sequence[str] = ("Speaker",),
    seed: int = 0,
    sample_rate: int = XTTS_SAMPLE_RATE,
    load_audio: LoadAudio | None = None,
    save_audio: SaveAudio | None = None,
) -> Path:
    """CSV → speaker-disjoint hold-out wavs + `holdout.csv`. Returns its path.

    Applies the same quality and length filters as `prepare_split`, so the
    hold-out audio looks like the training audio.
    """
    exclude = read_manifest_speakers(exclude_manifests)
    df = load_sada_csv(csv_path, dialect=dialect)
    df = filter_quality(df, environments=environments, genders=genders)
    df = filter_segments(df)
    df = df.assign(_speaker_key=speaker_keys(df, speaker_key_columns))

    picked = select_holdout(df, exclude_speakers=exclude, n_utterances=n_utterances, seed=seed)

    # Segment every row we need (targets + their references) exactly once.
    needed = sorted(set(picked.index) | set(picked["ref_index"]))
    seg_df = df.loc[needed]
    rows = build_manifest(
        seg_df,
        source_audio_dir=source_audio_dir,
        out_dir=out_dir,
        sample_rate=sample_rate,
        load_audio=load_audio,
        save_audio=save_audio,
    )
    by_label = {label: r for label, r in zip(_written_labels(seg_df, rows), rows, strict=True)}

    durations = _durations(df)
    items: list[HoldoutItem] = []
    for label, row in picked.iterrows():
        ref_label = row["ref_index"]
        if label not in by_label or ref_label not in by_label:
            logger.warning("Skipping hold-out row %s: audio missing", label)
            continue
        target = by_label[label]
        items.append(
            HoldoutItem(
                id=Path(target.wav_relpath).stem,
                text=str(row["ProcessedText"]),
                speaker=str(row["_speaker_key"]),
                target_wav=target.wav_relpath,
                ref_wav=by_label[ref_label].wav_relpath,
                target_seconds=float(durations[label]),
                ref_seconds=float(durations[ref_label]),
            )
        )
    if len(items) < n_utterances:
        raise RuntimeError(f"Only {len(items)} hold-out items written; source audio missing?")
    return write_holdout(items, out_dir)


def _written_labels(seg_df: pd.DataFrame, rows: Sequence[object]) -> list[object]:
    """Map `build_manifest` output rows back to `seg_df` index labels.

    `build_manifest` names each wav after the row's index label (last `_`-field)
    and skips rows whose audio is missing, so match on that suffix.
    """
    by_suffix = {f"{label:06d}": label for label in seg_df.index}
    return [by_suffix[Path(r.wav_relpath).stem.rsplit("_", 1)[1]] for r in rows]  # type: ignore[attr-defined]
