from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arabic_tts.data.holdout import (
    HoldoutItem,
    prepare_holdout,
    read_holdout,
    read_manifest_speakers,
    select_holdout,
    speaker_keys,
    write_holdout,
)


def _rows(speaker: str, n: int, *, show: str = "show", start_len: float = 2.0) -> list[dict]:
    return [
        {
            "FileName": f"{show}.wav",
            "ShowName": show,
            "ProcessedText": f"جملة رقم {i} للمتحدث",
            "SpeakerDialect": "Najdi",
            "SegmentStart": float(10 * i),
            "SegmentEnd": float(10 * i) + start_len + 0.5 * i,
            "Speaker": speaker,
            "Environment": "Clean",
            "SpeakerGender": "male",
        }
        for i in range(n)
    ]


def _df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df.assign(_speaker_key=speaker_keys(df))


def test_speaker_keys_single_and_composite():
    df = pd.DataFrame({"Speaker": ["A", "A"], "ShowName": ["s1", "s2"]})
    assert list(speaker_keys(df)) == ["A", "A"]
    assert list(speaker_keys(df, ("ShowName", "Speaker"))) == ["s1::A", "s2::A"]


def test_speaker_keys_missing_column():
    with pytest.raises(ValueError, match="ShowName"):
        speaker_keys(pd.DataFrame({"Speaker": ["A"]}), ("ShowName", "Speaker"))


def test_read_manifest_speakers(tmp_path: Path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("wavs/1.wav|نص|spk1\nwavs/2.wav|نص|spk2\n", encoding="utf-8")
    b.write_text("wavs/3.wav|نص|spk3\nbad\n", encoding="utf-8")
    assert read_manifest_speakers([a, b]) == {"spk1", "spk2", "spk3"}


def test_select_holdout_is_speaker_disjoint():
    df = _df(_rows("train1", 10) + _rows("eval1", 10) + _rows("new1", 6) + _rows("new2", 6))
    out = select_holdout(df, exclude_speakers={"train1", "eval1"}, n_utterances=8)
    assert len(out) == 8
    assert set(out["_speaker_key"]) == {"new1", "new2"}
    # Round-robin spreads targets across speakers.
    assert out["_speaker_key"].value_counts().to_dict() == {"new1": 4, "new2": 4}


def test_select_holdout_reference_is_same_speaker_and_not_target():
    df = _df(_rows("new1", 5) + _rows("new2", 5))
    out = select_holdout(df, exclude_speakers=set(), n_utterances=8)
    for label, row in out.iterrows():
        assert row["ref_index"] != label
        assert df.loc[row["ref_index"], "_speaker_key"] == row["_speaker_key"]
    # References are never used as targets.
    assert not set(out.index) & set(out["ref_index"])
    # Reference = that speaker's longest clip (last row per speaker here).
    assert set(out["ref_index"]) == {4, 9}


def test_select_holdout_skips_single_utterance_speakers():
    df = _df(_rows("solo", 1) + _rows("pair", 2))
    out = select_holdout(df, exclude_speakers=set(), n_utterances=1)
    assert list(out["_speaker_key"]) == ["pair"]


def test_select_holdout_raises_when_too_few():
    df = _df(_rows("new1", 3))
    with pytest.raises(ValueError, match="Only 2"):
        select_holdout(df, exclude_speakers=set(), n_utterances=5)


def test_select_holdout_deterministic():
    df = _df(_rows("a", 6) + _rows("b", 6) + _rows("c", 6))
    one = select_holdout(df, exclude_speakers=set(), n_utterances=7, seed=3)
    two = select_holdout(df, exclude_speakers=set(), n_utterances=7, seed=3)
    assert list(one.index) == list(two.index)


def test_holdout_roundtrip(tmp_path: Path):
    items = [HoldoutItem("x1", "نص, هنا", "spk", "wavs/x1.wav", "wavs/r.wav", 2.5, 8.25)]
    path = write_holdout(items, tmp_path)
    assert read_holdout(path) == items


def test_prepare_holdout_end_to_end(tmp_path: Path):
    csv = tmp_path / "test.csv"
    rows = _rows("seen", 6) + _rows("new1", 4, show="s2") + _rows("new2", 4, show="s3")
    rows.append({**_rows("new3", 1)[0], "SpeakerDialect": "Hijazi"})
    pd.DataFrame(rows).to_csv(csv, index=False)
    train_manifest = tmp_path / "metadata.csv"
    train_manifest.write_text("wavs/a.wav|نص|seen\n", encoding="utf-8")

    saved: list[Path] = []

    def fake_load(path: Path, sr: int):
        return np.zeros(sr * 60, dtype=np.float32), sr

    def fake_save(path: Path, wav: np.ndarray, sr: int):
        saved.append(path)

    out_dir = tmp_path / "holdout"
    path = prepare_holdout(
        csv,
        source_audio_dir=tmp_path,
        out_dir=out_dir,
        exclude_manifests=[train_manifest],
        n_utterances=6,
        load_audio=fake_load,
        save_audio=fake_save,
    )
    items = read_holdout(path)
    assert len(items) == 6
    assert {it.speaker for it in items} == {"new1", "new2"}
    for it in items:
        assert it.ref_wav != it.target_wav
        assert it.ref_seconds >= it.target_seconds
    # 6 targets + 2 references segmented, each once.
    assert len(saved) == 8
    assert {f"wavs/{p.name}" for p in saved} == {it.target_wav for it in items} | {
        it.ref_wav for it in items
    }


def test_prepare_split_writes_composite_speaker_key(tmp_path: Path):
    from arabic_tts.data.sada import prepare_split

    csv = tmp_path / "train.csv"
    pd.DataFrame(_rows("A", 2, show="s1") + _rows("A", 2, show="s2")).to_csv(csv, index=False)
    meta = prepare_split(
        csv,
        source_audio_dir=tmp_path,
        out_dir=tmp_path / "out",
        min_utterances_per_speaker=1,
        speaker_key_columns=("ShowName", "Speaker"),
        load_audio=lambda p, sr: (np.zeros(sr * 60, dtype=np.float32), sr),
        save_audio=lambda p, w, sr: None,
    )
    assert read_manifest_speakers([meta]) == {"s1::A", "s2::A"}
