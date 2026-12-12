from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Rate of the training/conditioning audio (prepared SADA wavs, DVAE input).
XTTS_SAMPLE_RATE: int = 22050
# Rate of the audio XTTS v2 *outputs* (HiFi-GAN decoder). Not the same as above.
XTTS_OUTPUT_SAMPLE_RATE: int = 24000
XTTS_MODEL_NAME: str = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_MODEL_DIRNAME: str = "tts_models--multilingual--multi-dataset--xtts_v2"


def default_xtts_dir() -> Path:
    """Where base XTTS v2 weights live.

    Mirrors Coqui's own lookup: `$TTS_HOME/tts`, else `$XDG_DATA_HOME/tts`,
    else `~/.local/share/tts`.
    """
    tts_home = os.environ.get("TTS_HOME")
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if tts_home:
        root = Path(tts_home).expanduser()
    elif xdg_data:
        root = Path(xdg_data).expanduser()
    else:
        root = Path.home() / ".local/share"
    return root / "tts" / XTTS_MODEL_DIRNAME


@dataclass(frozen=True)
class Paths:
    data_root: Path = Path("data/sada2022")
    prepared_root: Path = Path("data/sada_najdi_prepared")
    output_root: Path = Path("runs")
    xtts_dir: Path = field(default_factory=default_xtts_dir)
