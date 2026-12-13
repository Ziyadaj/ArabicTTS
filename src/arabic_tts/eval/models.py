"""GPU-backed components for the benchmark: XTTS synthesis, Whisper ASR, speaker encoder.

Everything heavy is imported inside functions so `arabic_tts.eval` imports in CI.
Each component is loaded, used, then closed, so only one model sits on the GPU.
"""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path

import numpy as np

from arabic_tts.eval.benchmark import SynthResult

logger = logging.getLogger(__name__)

WHISPER_MODEL = "openai/whisper-large-v3"
SPEAKER_MODEL = "microsoft/wavlm-base-plus-sv"
ASR_SAMPLE_RATE = 16000


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_audio_16k(path: Path) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(str(path), sr=ASR_SAMPLE_RATE, mono=True)
    return wav.astype(np.float32)


class XTTSSynthesizer:
    """Times conditioning and decoding separately, with CUDA syncs around each."""

    def __init__(
        self,
        model_dir: Path | None,
        *,
        checkpoint_path: Path | None = None,
        language: str = "ar",
        temperature: float = 0.7,
    ) -> None:
        from arabic_tts.inference.model import load_xtts

        self.handle = load_xtts(model_dir, checkpoint_path=checkpoint_path)
        self.language = language
        self.temperature = temperature

    def synth(self, text: str, ref_wav: Path, seed: int) -> SynthResult:
        import torch

        from arabic_tts.inference.model import get_conditioning, synthesize_from_conditioning

        torch.manual_seed(seed)
        _sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            cond = get_conditioning(self.handle, ref_wav)
            _sync()
            t1 = time.perf_counter()
            wav = synthesize_from_conditioning(
                self.handle, text, cond, language=self.language, temperature=self.temperature
            )
            _sync()
        t2 = time.perf_counter()
        return SynthResult(
            wav=wav,
            sample_rate=self.handle.sample_rate,
            conditioning_seconds=t1 - t0,
            inference_seconds=t2 - t1,
        )

    def close(self) -> None:
        del self.handle
        _free_gpu()


class WhisperASR:
    """Whisper large-v3 via transformers, forced to Arabic transcription."""

    def __init__(self, model_name: str = WHISPER_MODEL, *, language: str = "arabic") -> None:
        import torch
        from transformers import pipeline

        use_cuda = torch.cuda.is_available()
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            torch_dtype=torch.float16 if use_cuda else torch.float32,
            device="cuda:0" if use_cuda else "cpu",
        )
        self.language = language

    def transcribe(self, paths: list[Path]) -> list[str]:
        out: list[str] = []
        for p in paths:
            audio = {"raw": load_audio_16k(p), "sampling_rate": ASR_SAMPLE_RATE}
            res = self.pipe(
                audio,
                generate_kwargs={"language": self.language, "task": "transcribe"},
            )
            out.append(str(res["text"]).strip())
        return out

    def close(self) -> None:
        del self.pipe
        _free_gpu()


class SpeakerEncoder:
    """WavLM-base-plus speaker-verification x-vectors (independent of XTTS)."""

    def __init__(self, model_name: str = SPEAKER_MODEL) -> None:
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        # transformers warns that pos_conv weight_g/weight_v are "not used"; with
        # torch's weight-norm parametrization they are still loaded (embeddings
        # are identical across random seeds), so the warning is benign.
        self.model = WavLMForXVector.from_pretrained(model_name).to(self.device).eval()

    def embed(self, paths: list[Path]) -> np.ndarray:
        import torch

        vecs: list[np.ndarray] = []
        for p in paths:
            inputs = self.extractor(
                load_audio_16k(p), sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                emb = self.model(**inputs).embeddings
            vecs.append(emb.squeeze(0).float().cpu().numpy())
        return np.stack(vecs)

    def close(self) -> None:
        del self.model
        _free_gpu()
