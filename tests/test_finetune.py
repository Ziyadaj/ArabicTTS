from pathlib import Path

from arabic_tts.training.finetune import _resolve_restore_path, smoke_subset


def test_smoke_subset_is_small_and_deterministic():
    train = [{"i": i} for i in range(1000)]
    ev = [{"i": i} for i in range(50)]
    tr, e = smoke_subset(train, ev, n_train=200)
    assert len(tr) == 200 and len(e) == 20
    assert tr == train[:200]
    assert smoke_subset(train, ev, n_train=5)[1] == ev[:1]


def test_smoke_subset_with_fewer_samples_than_requested():
    tr, e = smoke_subset([{"i": 0}], [], n_train=200)
    assert len(tr) == 1 and e == []


def test_resolve_restore_path_none(tmp_path: Path):
    assert _resolve_restore_path(None, tmp_path) is None
