"""XTTS v2 decodes at 24 kHz; synth + Gradio must label audio with that rate."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from arabic_tts.cli import main
from arabic_tts.config import XTTS_OUTPUT_SAMPLE_RATE, XTTS_SAMPLE_RATE
from arabic_tts.inference import model as xtts
from arabic_tts.inference.gradio_app import generate


def _handle(rate: int = XTTS_OUTPUT_SAMPLE_RATE) -> xtts.XTTSHandle:
    return xtts.XTTSHandle(model=None, config=None, sample_rate=rate)


def _fake_synth(handle, text, speaker_wav, **_kwargs) -> np.ndarray:
    return np.zeros(handle.sample_rate // 2, dtype=np.float32)  # 0.5 s


def test_output_rate_differs_from_training_rate():
    assert XTTS_OUTPUT_SAMPLE_RATE == 24000
    assert XTTS_SAMPLE_RATE == 22050


def test_handle_defaults_to_24k():
    assert xtts.XTTSHandle(model=None, config=None).sample_rate == 24000


def test_output_sample_rate_reads_config():
    cfg = SimpleNamespace(audio=SimpleNamespace(output_sample_rate=24000))
    assert xtts.output_sample_rate(cfg) == 24000
    assert xtts.output_sample_rate(SimpleNamespace()) == 24000


def test_gradio_generate_labels_audio_24k():
    rate, audio = generate(_handle(), "مرحبا", "ref.wav", "Arabic", 0.7, True, synth_fn=_fake_synth)
    assert rate == 24000
    assert len(audio) == 12000


def test_gradio_generate_normalizes_arabic():
    seen: dict = {}

    def capture(handle, text, speaker_wav, **kwargs):
        seen["text"] = text
        seen["language"] = kwargs["language"]
        return np.zeros(10, dtype=np.float32)

    generate(_handle(), "كِتَابٌ؟", "ref.wav", "Arabic", 0.7, True, synth_fn=capture)
    assert seen == {"text": "كتاب?", "language": "ar"}


@pytest.mark.parametrize(("text", "ref"), [("", "ref.wav"), ("مرحبا", "")])
def test_gradio_generate_rejects_missing_input(text, ref):
    with pytest.raises(ValueError):
        generate(_handle(), text, ref, "Arabic", 0.7, True, synth_fn=_fake_synth)


def test_synth_cli_writes_24k_wav(tmp_path: Path, monkeypatch):
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), np.zeros(22050, dtype=np.float32), 22050)
    out = tmp_path / "out.wav"

    monkeypatch.setattr(xtts, "load_xtts", lambda model_dir=None, **_: _handle())
    monkeypatch.setattr(xtts, "synthesize", _fake_synth)

    result = CliRunner().invoke(
        main, ["synth", "--text", "مرحبا", "--speaker-wav", str(ref), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    info = sf.info(str(out))
    assert info.samplerate == 24000
    assert info.frames == 12000
