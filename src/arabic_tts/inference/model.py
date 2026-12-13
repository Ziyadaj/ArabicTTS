"""Thin wrapper around Coqui XTTS v2 for inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arabic_tts.config import XTTS_OUTPUT_SAMPLE_RATE, default_xtts_dir

logger = logging.getLogger(__name__)


@dataclass
class XTTSHandle:
    model: object  # Xtts (kept loose so this module imports without TTS installed)
    config: object
    # XTTS v2 decodes at 24 kHz; overwritten from config.audio.output_sample_rate on load.
    sample_rate: int = XTTS_OUTPUT_SAMPLE_RATE


def output_sample_rate(config: object) -> int:
    """Output rate declared by an XTTS config, falling back to 24 kHz."""
    audio = getattr(config, "audio", None)
    rate = getattr(audio, "output_sample_rate", None)
    return int(rate) if rate else XTTS_OUTPUT_SAMPLE_RATE


def load_xtts(
    model_dir: Path | None = None,
    *,
    checkpoint_path: Path | None = None,
    use_cuda: bool | None = None,
) -> XTTSHandle:
    """Load XTTS v2.

    `model_dir` holds the base assets (`config.json`, `model.pth`, `vocab.json`).
    To load a fine-tuned GPT checkpoint written by the trainer (e.g.
    `runs/<run>/best_model.pth`), pass it as `checkpoint_path`; the config and
    tokenizer still come from `model_dir`, as in Coqui's own fine-tune demo.
    """
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    model_dir = model_dir or default_xtts_dir()
    config_path = model_dir / "config.json"
    model_file = checkpoint_path or (model_dir / "model.pth")
    if not config_path.is_file():
        raise FileNotFoundError(f"XTTS config not found: {config_path}")
    if not model_file.is_file():
        raise FileNotFoundError(f"XTTS checkpoint not found: {model_file}")

    config = XttsConfig()
    config.load_json(str(config_path))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        checkpoint_dir=str(model_dir),
        checkpoint_path=str(model_file),
        vocab_path=str(model_dir / "vocab.json"),
        eval=True,
    )

    if use_cuda is None:
        use_cuda = torch.cuda.is_available()
    if use_cuda:
        model.cuda()
    else:
        logger.warning("CUDA unavailable — running XTTS on CPU (slow).")

    return XTTSHandle(model=model, config=config, sample_rate=output_sample_rate(config))


def get_conditioning(handle: XTTSHandle, speaker_wav: str | Path) -> tuple[object, object]:
    """Speaker conditioning (GPT latent + decoder embedding) for a reference clip."""
    return handle.model.get_conditioning_latents(  # type: ignore[attr-defined]
        audio_path=str(speaker_wav),
        gpt_cond_len=30,
        gpt_cond_chunk_len=4,
        max_ref_length=60,
    )


def synthesize_from_conditioning(
    handle: XTTSHandle,
    text: str,
    conditioning: tuple[object, object],
    *,
    language: str = "ar",
    temperature: float = 0.7,
) -> np.ndarray:
    gpt_cond_latent, speaker_embedding = conditioning
    out = handle.model.inference(  # type: ignore[attr-defined]
        text,
        language,
        gpt_cond_latent,
        speaker_embedding,
        temperature=temperature,
    )
    return np.asarray(out["wav"], dtype=np.float32)


def synthesize(
    handle: XTTSHandle,
    text: str,
    speaker_wav: str | Path,
    *,
    language: str = "ar",
    temperature: float = 0.7,
) -> np.ndarray:
    """Synthesize `text` in the voice of `speaker_wav`. Returns audio at `handle.sample_rate`."""
    conditioning = get_conditioning(handle, speaker_wav)
    return synthesize_from_conditioning(
        handle, text, conditioning, language=language, temperature=temperature
    )
