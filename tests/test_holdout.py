from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arabic_tts.data.holdout import (
    HoldoutItem,
    load_pool,
    plan_holdout_shows,
    prepare_holdout,
    read_holdout,
    read_manifest_shows,
    read_manifest_speakers,
    select_holdout,
    show_groups,
    write_holdout,
)
from arabic_tts.data.sada import speaker_keys


def _rows(
    speaker: str, n: int, *, show: str = "show", start_len: float = 2.0, gender: str = "Male"
) -> list[dict]:
    return [
        {
            "FileName": f"{show}.wav",
            "ShowName": show,
            "ProcessedText": f"جملة رقم {i} للمتحدث",
            "SpeakerDialect": "Najdi",
            "SegmentStart": float(10 * i),
            "SegmentEnd": float(10 * i) + start_len + 0.5 * i,
            "Speaker": speaker,
            "Environment": "Clean -- نظيف",
            "SpeakerGender": gender,
        }
        for i in range(n)
    ]


def _df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df.assign(_speaker_key=speaker_keys(df, ("Speaker",)))


def test_speaker_keys_single_and_composite():
    df = pd.DataFrame({"Speaker": ["A", "A"], "ShowName": ["s1", "s2"], "FileName": ["f", "g"]})
    assert list(speaker_keys(df, ("Speaker",))) == ["A", "A"]
    # Default: SADA speaker IDs are only unique within one audio file.
    assert list(speaker_keys(df)) == ["f::A", "g::A"]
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


def _manifest(dir_: Path, speakers: list[str], shows: list[str]) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    meta = dir_ / "metadata.csv"
    meta.write_text("".join(f"wavs/x.wav|نص|{s}\n" for s in speakers), encoding="utf-8")
    (dir_ / "shows.txt").write_text("\n".join(shows) + "\n", encoding="utf-8")
    return meta


def _fake_io():
    saved: list[Path] = []

    def load(path: Path, sr: int):
        return np.zeros(sr * 60, dtype=np.float32), sr

    def save(path: Path, wav: np.ndarray, sr: int):
        saved.append(path)

    return saved, load, save


def test_prepare_holdout_end_to_end(tmp_path: Path):
    csv = tmp_path / "test.csv"
    rows = (
        _rows("Speaker1", 6, show="seen")
        + _rows("Speaker1", 4, show="s2")
        + _rows("Speaker2", 4, show="s3", gender="Female")
        + _rows("Other Speakers متحدثين آخرين", 5, show="s2")
    )
    rows.append({**_rows("Speaker3", 1, show="s2")[0], "SpeakerDialect": "Hijazi"})
    pd.DataFrame(rows).to_csv(csv, index=False)
    train = _manifest(tmp_path / "train", ["seen.wav::Speaker1"], ["seen"])

    saved, load, save = _fake_io()
    path = prepare_holdout(
        [csv],
        source_audio_dir=tmp_path,
        out_dir=tmp_path / "holdout",
        shows={"s2", "s3"},
        exclude_manifests=[train],
        n_utterances=6,
        load_audio=load,
        save_audio=save,
    )
    items = read_holdout(path)
    assert len(items) == 6
    # Pooled "Other Speakers" label is never used as a speaker.
    assert {it.speaker for it in items} == {"s2.wav::Speaker1", "s3.wav::Speaker2"}
    for it in items:
        assert it.ref_wav != it.target_wav
        assert it.ref_seconds >= it.target_seconds
    # 6 targets + 2 references segmented, each once.
    assert len(saved) == 8
    assert {f"wavs/{p.name}" for p in saved} == {it.target_wav for it in items} | {
        it.ref_wav for it in items
    }
    assert (tmp_path / "holdout" / "shows.txt").read_text().split() == ["s2", "s3"]


def test_prepare_holdout_refuses_show_overlap(tmp_path: Path):
    csv = tmp_path / "test.csv"
    pd.DataFrame(_rows("Speaker1", 4, show="s2")).to_csv(csv, index=False)
    train = _manifest(tmp_path / "train", ["other.wav::Speaker1"], ["s2"])
    _, load, save = _fake_io()
    with pytest.raises(ValueError, match="also appear"):
        prepare_holdout(
            [csv],
            source_audio_dir=tmp_path,
            out_dir=tmp_path / "h",
            shows={"s2"},
            exclude_manifests=[train],
            n_utterances=1,
            load_audio=load,
            save_audio=save,
        )


def test_read_manifest_shows_requires_shows_file(tmp_path: Path):
    meta = tmp_path / "metadata.csv"
    meta.write_text("wavs/a.wav|نص|s\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        read_manifest_shows([meta])


def test_plan_holdout_shows_picks_cheapest_shows(tmp_path: Path):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(
        _rows("Speaker1", 10, show="big") + _rows("Speaker1", 3, show="small", gender="Female")
    ).to_csv(train_csv, index=False)
    pd.DataFrame(
        _rows("Speaker1", 4, show="tiny") + _rows("Speaker2", 4, show="big", gender="Female")
    ).to_csv(test_csv, index=False)
    pool = load_pool([train_csv, test_csv])
    shows, table = plan_holdout_shows(pool, min_targets=4, min_shows=2)
    # "tiny" costs 0 train hours, "small" is next; together they give 3 + 2 = 5 targets.
    assert shows == ["small", "tiny"]
    assert table.set_index("group").loc["big", "chosen"] == False  # noqa: E712
    assert table.set_index("group").loc["tiny", "train_hours"] == 0


def test_show_groups_merge_programme_variants():
    g = show_groups(
        [
            "شباب البومب",
            "مسلسل شباب البومب",
            "شير شات",
            "شير شاتشير شات",
            "مسافات إنسانية",
            "جد x مسافات إنسانية",
            "مطبخ ضحى",
            "ضحى مع القصار",
        ]
    )
    assert g["مسلسل شباب البومب"] == g["شباب البومب"]
    assert g["شير شاتشير شات"] == g["شير شات"]
    assert g["جد x مسافات إنسانية"] == g["مسافات إنسانية"]
    # Sharing a word is not enough.
    assert g["مطبخ ضحى"] != g["ضحى مع القصار"]


def test_plan_reserves_whole_programme_group(tmp_path: Path):
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    pd.DataFrame(_rows("Speaker1", 10, show="مسلسل شباب البومب")).to_csv(train_csv, index=False)
    pd.DataFrame(
        _rows("Speaker1", 4, show="شباب البومب") + _rows("Speaker2", 4, show="x", gender="Female")
    ).to_csv(test_csv, index=False)
    shows, _ = plan_holdout_shows(load_pool([train_csv, test_csv]), min_targets=6)
    # Choosing the cheap variant drags the training variant along with it.
    assert {"شباب البومب", "مسلسل شباب البومب"} <= set(shows)


def test_plan_holdout_shows_raises_when_not_enough(tmp_path: Path):
    csv = tmp_path / "train.csv"
    pd.DataFrame(_rows("Speaker1", 3, show="a")).to_csv(csv, index=False)
    with pytest.raises(ValueError):
        plan_holdout_shows(load_pool([csv]), min_targets=50)


def test_prepare_split_default_key_excluded_shows_and_shows_file(tmp_path: Path):
    from arabic_tts.data.sada import prepare_split

    csv = tmp_path / "train.csv"
    pd.DataFrame(
        _rows("Speaker1", 2, show="s1")
        + _rows("Speaker1", 2, show="s2")
        + _rows("Speaker1", 2, show="r")
    ).to_csv(csv, index=False)
    out = tmp_path / "out"
    meta = prepare_split(
        csv,
        source_audio_dir=tmp_path,
        out_dir=out,
        min_utterances_per_speaker=1,
        exclude_shows={"r"},
        load_audio=lambda p, sr: (np.zeros(sr * 60, dtype=np.float32), sr),
        save_audio=lambda p, w, sr: None,
    )
    # Same per-file label in two files → two speakers; reserved show dropped.
    assert read_manifest_speakers([meta]) == {"s1.wav::Speaker1", "s2.wav::Speaker1"}
    assert read_manifest_shows([meta]) == {"s1", "s2"}
