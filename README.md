# ArabicTTS

Fine-tune and serve [Coqui XTTS v2](https://github.com/coqui-ai/TTS) for **Najdi
Arabic** voice cloning, using the [SADA 2022](https://arabicspeech.org/) dataset.

- Data prep: SADA CSVs → segmented wavs + LJSpeech-style manifest
- Fine-tune: Coqui's `GPTTrainer` recipe, tuned for a single **RTX 4080 (16 GB)**
- Serve: Gradio UI + `arabic-tts synth` CLI for one-shot synthesis
- Dockerfile + `docker compose` with NVIDIA GPU passthrough
- Ruff-clean, pytest-tested, CI-gated

## Layout

```
src/arabic_tts/
  cli.py              # `arabic-tts ...` entrypoint (click)
  config.py           # paths + constants
  data/
    text.py           # Arabic text normalization
    sada.py           # SADA CSV → segmented wavs + metadata.csv
    formatter.py      # Coqui dataset formatter for the prepared corpus
  inference/
    model.py          # XTTS v2 loader + synthesize()
    gradio_app.py     # Gradio voice-cloning UI
  training/
    finetune.py       # XTTS v2 GPT fine-tune recipe
  data/holdout.py     # speaker-disjoint benchmark set
  eval/
    metrics.py        # WER/CER, cosine, bootstrap CIs (pure Python)
    models.py         # XTTS / Whisper large-v3 / WavLM speaker encoder wrappers
    benchmark.py      # base vs fine-tuned benchmark loop + report
scripts/              # convenience runners
tests/                # unit tests (no GPU required)
notebooks/            # historical notebook
```

## Requirements

- **Linux** with an NVIDIA GPU (tested target: RTX 4080, driver ≥ 535, CUDA 12.1)
- **Python 3.10 or 3.11** (Coqui TTS 0.22 is incompatible with 3.12)
- [`uv`](https://github.com/astral-sh/uv) — install via `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Docker + NVIDIA Container Toolkit (if using the Docker path)
- ~20 GB free disk for XTTS v2 base assets + prepared SADA shards
- SADA 2022 dataset under `data/sada2022/` (you must request access separately)

## Install — bare metal (recommended for training)

```zsh
git clone https://github.com/Ziyadaj/ArabicTTS.git
cd ArabicTTS

uv venv --python 3.11 .venv
source .venv/bin/activate

# Heavy stack: torch cu121 + TTS + gradio
uv pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
  -e '.[tts,dev]'

# Sanity check that CUDA is visible.
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

## Install — Docker (recommended for serving)

```zsh
# Build once.
docker compose build

# Run the Gradio UI on http://localhost:7860
docker compose up

# Run an arbitrary CLI command inside the image (e.g. training).
docker compose run --rm arabic-tts \
  arabic-tts train --dataset data/sada_najdi_prepared --out runs/exp1
```

The compose file mounts `./data`, `./runs`, and `./cache` into the container
and grants access to all NVIDIA GPUs.

## Usage

All subcommands are exposed through a single entry point:

```zsh
arabic-tts --help
```

### 1. Download XTTS v2 base weights

```zsh
arabic-tts download-xtts
```

Drops the five files (`model.pth`, `config.json`, `dvae.pth`, `mel_stats.pth`,
`vocab.json`) into `$TTS_HOME/tts/tts_models--multilingual--multi-dataset--xtts_v2/`
(falling back to `$XDG_DATA_HOME/tts/...`, then `~/.local/share/tts/...`, as Coqui does).
`arabic-tts train` will also download these on demand into the run directory.

### 2. Pull SADA 2022 from Kaggle

SADA is gated behind a Kaggle dataset terms click-through. One-time setup:

1. `pip install kaggle` (already in the lite deps).
2. https://www.kaggle.com/settings → **Create New Token** → save `kaggle.json`
   to `~/.kaggle/kaggle.json` (chmod 600).
3. Visit https://www.kaggle.com/datasets/sdaiancai/sada2022 once in a browser
   and accept the dataset terms. The CLI returns 403 until you do this.

Then:

```zsh
arabic-tts download-sada --dest data
```

Pulls the zip into `data/`, unzips into `data/extracted/`, and verifies that
`train.csv`, `valid.csv`, `test.csv`, and the long `.wav` files are present.
Plan for **~50–100 GB** of disk for the raw download and several hundred GB
more if you materialize all dialects as segmented per-utterance wavs (Najdi
alone after filtering is much smaller).

### 3. Inspect what's actually in there

The dataset's per-dialect hour breakdown isn't published, so confirm Najdi is
big enough for your goals before cutting wavs:

```zsh
arabic-tts inspect-sada --csv data/extracted/sada2022/train.csv
arabic-tts inspect-sada --csv data/extracted/sada2022/train.csv --dialect Najdi
```

Reports total hours, per-dialect / per-environment / per-gender hours, and the
top 10 speakers by utterance count.

### 4. Prepare the Najdi split

Convert SADA's long files into one-wav-per-utterance at 22050 Hz with
sensible filters (Clean only, named gender, single speaker, length 1–11 s,
speaker-balanced):

```zsh
arabic-tts prepare-sada \
  --csv       data/extracted/sada2022/train.csv \
  --audio-dir data/extracted/sada2022 \
  --out       data/sada_najdi_prepared
```

Useful knobs:

- `--environments Clean,Music` — keep extra environments (default `Clean`).
- `--genders male,female,unknown` — keep all (default skips unknown).
- `--max-utterances 200` — cap per-speaker so no one voice dominates.
- `--min-utterances 5` — drop speakers with too little data to learn.
- `--max-hours 30` — total-hour budget; randomly subsamples to fit.

Output: `wavs/*.wav`, `metadata.csv` (`wav|text|speaker`), and `reference.txt`
pointing at a clip the trainer will auto-use as the periodic test_sentences
speaker reference. Run again on `valid.csv` for the eval split and pass it to
`train --eval-dataset`.

Filters match the English part of SADA's bilingual labels, case-insensitive
(`Clean -- نظيف`, `Male`), and drop pooled speaker labels (`Other Speakers`,
`More than 1 speaker`). SADA's `Speaker` IDs are only unique within one audio
file, so the speaker key defaults to `FileName,Speaker` (`--speaker-key`).

### 4b. Reserve shows for a disjoint benchmark set

SADA has no global speaker IDs and its splits share shows (a host recurs across
episodes), so "speakers not in training" is enforced at the **show** level.
Pick the shows first, leave them out of every prepared split, then draw the
hold-out set only from them:

```zsh
# 1. Choose shows: fewest filtered training hours first, until they supply
#    >= 100 targets (speakers with >= 2 clips), >= 2 shows and both genders.
arabic-tts plan-holdout-shows \
  --csv data/extracted/train.csv --csv data/extracted/valid.csv --csv data/extracted/test.csv \
  --out data/holdout_shows.txt

# 2. Prepare train and eval splits without them.
arabic-tts prepare-sada --csv data/extracted/train.csv --audio-dir data/extracted \
  --out data/sada_najdi_prepared --max-hours 30 --exclude-shows data/holdout_shows.txt
arabic-tts prepare-sada --csv data/extracted/valid.csv --audio-dir data/extracted \
  --out data/sada_najdi_valid --exclude-shows data/holdout_shows.txt

# 3. Hold-out set: targets + a different clip of the same speaker as reference.
arabic-tts make-holdout \
  --csv data/extracted/train.csv --csv data/extracted/valid.csv --csv data/extracted/test.csv \
  --audio-dir data/extracted --shows data/holdout_shows.txt \
  --exclude-manifest data/sada_najdi_prepared/metadata.csv \
  --exclude-manifest data/sada_najdi_valid/metadata.csv \
  --out data/sada_najdi_holdout -n 100
```

`make-holdout` refuses to run if a reserved show appears in a manifest's
`shows.txt` or a speaker key is shared. Same quality/length filters as
`prepare-sada`. Output: `wavs/` and `holdout.csv`
(`id|text|speaker|target_wav|ref_wav|target_seconds|ref_seconds`).

### 5. Fine-tune

```zsh
# Sanity-check the whole pipeline in ~3 minutes before spending hours.
arabic-tts train --dataset data/sada_najdi_prepared --out runs/smoke --smoke

# Real run.
arabic-tts train \
  --dataset data/sada_najdi_prepared \
  --out     runs/xtts_najdi_01 \
  --epochs  30

# Resume from the latest checkpoint.
arabic-tts train --dataset data/sada_najdi_prepared --out runs/xtts_najdi_01 --resume latest
```

Defaults target a single RTX 4080 (16 GB): `batch_size=2`, `grad_accum=32`
(effective batch = 64), `max_wav_length=11s`. Tune `--batch-size` /
`--grad-accum` if you hit OOM. The trainer logs CUDA device info on startup.

Watch training:

```zsh
tensorboard --logdir runs/
```

### 5b. Benchmark base vs fine-tuned

```zsh
arabic-tts benchmark \
  --holdout data/sada_najdi_holdout/holdout.csv \
  --finetuned-checkpoint runs/xtts_najdi_01/<run>/best_model.pth \
  --out runs/bench_01
```

For each hold-out item and each system it synthesises the text with the
speaker's reference clip (fixed per-utterance seed, temperature 0.7), then:

- **WER / CER**: Whisper large-v3 (forced Arabic) transcript vs the reference
  text, `normalize_arabic` on both sides. `*_sadanorm` additionally applies
  SADA's own ProcessedText rules to both sides (alef forms → ا, punctuation
  removed), since the reference text is already normalised that way.
- **speaker_sim**: cosine between `microsoft/wavlm-base-plus-sv` x-vectors of
  the reference clip and the output (an encoder independent of XTTS).
- **rtf**: (conditioning + decoding wall time) / output duration on the GPU,
  after warm-up, with CUDA syncs; `rtf_decode` excludes conditioning.

The original recordings are scored too (`ground_truth`): the ASR ceiling for
WER and natural same-speaker similarity. Means come with 95% percentile
bootstrap CIs, plus paired fine-tuned − base differences. Writes
`per_utterance.csv`, `summary.json`, `summary.md` and all wavs under `--out`.

The fine-tuned model loads the trainer checkpoint into the base config and
tokenizer (`--base-dir`, default `$TTS_HOME/...`).

### 6. Serve the Gradio UI

```zsh
arabic-tts serve                                   # uses the base XTTS v2
arabic-tts serve --model-dir runs/xtts_najdi_01/best_model  # fine-tuned
```

Open http://localhost:7860. Upload a 5–30 s reference clip, paste Arabic text,
hit Generate.

### 7. One-shot CLI synthesis

```zsh
arabic-tts synth \
  --text "مرحبا، كيف حالك اليوم؟" \
  --speaker-wav samples/reference.wav \
  --out out.wav
```

Output wavs are written at the model's output rate (24 kHz for XTTS v2; the
22.05 kHz rate is only the training-input rate).

## Development

```zsh
uv pip install -e '.[dev]'
ruff format src tests scripts
ruff check src tests scripts
pytest -q
```

The `dev` extra is lightweight (no torch / TTS) — enough for lint + unit tests
to run in CI on a stock Ubuntu runner.

## Known gotchas

- **Coqui TTS is archived upstream.** It still installs and works, but is
  pinned in `pyproject.toml` to `TTS==0.22.0` (the last release). Don't
  upgrade `torch`/`transformers` past the pins without testing.
- **Python 3.12 is not supported** by Coqui TTS 0.22 — stick to 3.10 or 3.11.
- **`espeak-ng` must be on PATH** for text-cleaner phoneme fallbacks. The
  Dockerfile installs it; on a host machine run `sudo apt install espeak-ng`.
- **SADA access** is gated; this repo does not ship any dataset files.
- **XTTS license.** The XTTS v2 weights are under the [Coqui Public Model
  License](https://coqui.ai/cpml). Review before shipping anything trained on
  top.

## License

- **Code**: MIT.
- **XTTS v2 weights** (downloaded by `arabic-tts download-xtts`): governed by
  the [Coqui Public Model License](https://coqui.ai/cpml).
- **SADA 2022 dataset** (pulled by `arabic-tts download-sada`): **CC BY-NC-SA
  4.0** — non-commercial, attribution required, share-alike. **Models
  fine-tuned on SADA inherit these terms** and cannot be released
  commercially. Cite Alharbi et al., "SADA: Saudi Audio Dataset for Arabic,"
  IEEE ICASSP 2024.
