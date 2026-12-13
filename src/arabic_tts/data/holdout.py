"""Show-disjoint, speaker-disjoint hold-out (benchmark) set.

The benchmark must use voices the model never heard. SADA has no global speaker
IDs (`Speaker` is unique only within one audio file), so excluding file-level
speaker labels is not enough: a show's host recurs across its episodes. We
therefore reserve whole *shows*: they are excluded from the training and eval
manifests (`prepare-sada --exclude-shows`) and the hold-out is drawn only from
them. Each target is paired with a *different* clip of the same (file-level)
speaker as the voice reference.

Output (`holdout.csv`, pipe-delimited, with header):
`id|text|speaker|target_wav|ref_wav|target_seconds|ref_seconds`, paths relative
to the hold-out directory.
"""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from arabic_tts.config import XTTS_SAMPLE_RATE
from arabic_tts.data.sada import (
    DEFAULT_SPEAKER_KEY,
    SHOWS_FILENAME,
    LoadAudio,
    SaveAudio,
    build_manifest,
    filter_quality,
    filter_segments,
    load_sada_csv,
    speaker_keys,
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


@dataclass(frozen=True)
class HoldoutItem:
    id: str
    text: str
    speaker: str
    target_wav: str
    ref_wav: str
    target_seconds: float
    ref_seconds: float


def read_manifest_speakers(paths: Iterable[Path]) -> set[str]:
    """Speakers (3rd column) of one or more `wav|text|speaker` manifests."""
    speakers: set[str] = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="|"):
                if len(row) >= 3:
                    speakers.add(row[2])
    return speakers


def read_manifest_shows(paths: Iterable[Path]) -> set[str]:
    """Shows used by prepared splits (`shows.txt` written next to each manifest)."""
    shows: set[str] = set()
    for path in paths:
        f = Path(path).parent / SHOWS_FILENAME
        if not f.is_file():
            raise FileNotFoundError(
                f"{f} missing: re-run prepare-sada so the split records its shows; "
                "show-disjointness cannot be checked without it."
            )
        shows |= {line for line in f.read_text(encoding="utf-8").splitlines() if line}
    return shows


def read_show_list(path: Path) -> set[str]:
    return {line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()}


def load_pool(
    csv_paths: Sequence[Path],
    *,
    dialect: str = "Najdi",
    environments: tuple[str, ...] | None = ("Clean",),
    genders: tuple[str, ...] | None = ("male", "female"),
    speaker_key_columns: Sequence[str] = DEFAULT_SPEAKER_KEY,
) -> pd.DataFrame:
    """Filtered rows of several SADA CSVs, with `_speaker_key` and `_split` columns.

    Uses the same quality/length filters as `prepare_split`.
    """
    frames = []
    for path in csv_paths:
        df = load_sada_csv(path, dialect=dialect)
        df = filter_quality(df, environments=environments, genders=genders)
        df = filter_segments(df)
        frames.append(df.assign(_split=Path(path).stem))
    pool = pd.concat(frames, ignore_index=True)
    return pool.assign(_speaker_key=speaker_keys(pool, speaker_key_columns))


_SHOW_PREFIXES = ("مسلسل", "برنامج")
_ALEF_RE = re.compile("[أإآٱ]")
MIN_SHOW_KEY_CHARS = 4


def _show_key(name: str) -> str:
    """Name with series/programme prefixes, alef variants and spaces removed."""
    words = [w for w in str(name).split() if w not in _SHOW_PREFIXES]
    return _ALEF_RE.sub("ا", "".join(words))


def show_groups(shows: Iterable[str]) -> dict[str, str]:
    """Map each show to a group label; variants of one programme share a group.

    SADA lists some programmes under several names (`شباب البومب` and
    `مسلسل شباب البومب`, `شير شات` and `شير شاتشير شات`). Two shows are merged
    when, after `_show_key`, one name contains the other. Deliberately
    conservative: over-merging only costs a little training data, while a
    missed variant would leak hold-out voices into training. The group label is
    the alphabetically first member.
    """
    names = sorted(set(shows))
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keys = {n: _show_key(n) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ka, kb = keys[a], keys[b]
            short, long_ = sorted((ka, kb), key=len)
            if len(short) >= MIN_SHOW_KEY_CHARS and short in long_:
                ra, rb = find(a), find(b)
                parent[max(ra, rb)] = min(ra, rb)
    return {n: find(n) for n in names}


def plan_holdout_shows(
    pool: pd.DataFrame, *, min_targets: int = 100, min_shows: int = 2
) -> tuple[list[str], pd.DataFrame]:
    """Choose the shows to reserve for the hold-out set.

    Shows are first merged into programme groups (`show_groups`); a group is
    reserved or kept whole. Rule: rank groups by the filtered training hours
    they would remove (fewest first, ties by name), then add groups until they
    supply >= `min_targets` targets, span >= `min_shows` groups and include both
    genders. Returns every show of the chosen groups and the per-group table.
    """
    groups = show_groups(pool["ShowName"].astype(str))
    dur = pool["SegmentEnd"].astype(float) - pool["SegmentStart"].astype(float)
    pool = pool.assign(_dur=dur, _group=pool["ShowName"].astype(str).map(groups))
    is_train = pool["_split"] == "train"
    is_female = _label_lower(pool["SpeakerGender"]) == "female"
    counts = pool.groupby(["_group", "_speaker_key"]).size()
    table = pd.DataFrame(
        {
            "train_hours": pool[is_train].groupby("_group")["_dur"].sum() / 3600.0,
            "rows": pool.groupby("_group").size(),
            "targets": (counts[counts >= 2] - 1).groupby(level=0).sum(),
            "female_rows": pool[is_female].groupby("_group").size(),
            "shows": pool.groupby("_group")["ShowName"].agg(lambda x: " | ".join(sorted(set(x)))),
        }
    )
    table[["train_hours", "rows", "targets", "female_rows"]] = table[
        ["train_hours", "rows", "targets", "female_rows"]
    ].fillna(0)
    table = table[table["targets"] > 0].reset_index(names="group")
    table = table.sort_values(["train_hours", "group"]).reset_index(drop=True)

    chosen: list[str] = []
    targets = female = male = 0.0
    for _, row in table.iterrows():
        chosen.append(row["group"])
        targets += row["targets"]
        female += row["female_rows"]
        male += row["rows"] - row["female_rows"]
        if targets >= min_targets and len(chosen) >= min_shows and female > 0 and male > 0:
            break
    else:
        raise ValueError(f"All candidate shows together give only {targets:.0f} targets.")
    table["chosen"] = table["group"].isin(chosen)
    shows = sorted(n for n, g in groups.items() if g in chosen)
    return shows, table


def _label_lower(col: pd.Series) -> pd.Series:
    return col.astype(str).str.split("--").str[0].str.strip().str.lower()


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
    csv_paths: Sequence[Path],
    *,
    source_audio_dir: Path,
    out_dir: Path,
    shows: set[str],
    exclude_manifests: Sequence[Path],
    n_utterances: int = 100,
    dialect: str = "Najdi",
    environments: tuple[str, ...] | None = ("Clean",),
    genders: tuple[str, ...] | None = ("male", "female"),
    speaker_key_columns: Sequence[str] = DEFAULT_SPEAKER_KEY,
    seed: int = 0,
    sample_rate: int = XTTS_SAMPLE_RATE,
    load_audio: LoadAudio | None = None,
    save_audio: SaveAudio | None = None,
) -> Path:
    """SADA CSVs → hold-out wavs + `holdout.csv` from the reserved `shows`.

    Refuses to run unless the reserved shows are absent from every excluded
    manifest (train and eval) and no speaker key is shared with them.
    Applies the same quality and length filters as `prepare_split`.
    """
    used_shows = read_manifest_shows(exclude_manifests)
    overlap = shows & used_shows
    if overlap:
        raise ValueError(f"Hold-out shows also appear in train/eval manifests: {sorted(overlap)}")
    exclude = read_manifest_speakers(exclude_manifests)

    df = load_pool(
        csv_paths,
        dialect=dialect,
        environments=environments,
        genders=genders,
        speaker_key_columns=speaker_key_columns,
    )
    df = df[df["ShowName"].isin(shows)]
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
    (out_dir / SHOWS_FILENAME).write_text("\n".join(sorted(shows)) + "\n", encoding="utf-8")
    return write_holdout(items, out_dir)


def _written_labels(seg_df: pd.DataFrame, rows: Sequence[object]) -> list[object]:
    """Map `build_manifest` output rows back to `seg_df` index labels.

    `build_manifest` names each wav after the row's index label (last `_`-field)
    and skips rows whose audio is missing, so match on that suffix.
    """
    by_suffix = {f"{label:06d}": label for label in seg_df.index}
    return [by_suffix[Path(r.wav_relpath).stem.rsplit("_", 1)[1]] for r in rows]  # type: ignore[attr-defined]
