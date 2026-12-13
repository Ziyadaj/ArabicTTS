"""Command-line entry point: `arabic-tts ...`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click

from arabic_tts import __version__
from arabic_tts.config import default_xtts_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@click.group()
@click.version_option(__version__, prog_name="arabic-tts")
def main() -> None:
    """Fine-tune and serve XTTS v2 for Najdi Arabic."""


@main.command("prepare-sada")
@click.option(
    "--csv",
    "csv_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="SADA split CSV (e.g. train.csv).",
)
@click.option(
    "--audio-dir",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Directory containing SADA source wav files.",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="Where to write wavs/ and metadata.csv.",
)
@click.option("--dialect", default="Najdi", show_default=True)
@click.option(
    "--environments",
    default="Clean",
    show_default=True,
    help="Comma-separated env list (Clean,Car,Music,Noisy). Empty string keeps all.",
)
@click.option(
    "--genders",
    default="male,female",
    show_default=True,
    help="Comma-separated genders (male,female,unknown). Empty string keeps all.",
)
@click.option(
    "--min-utterances", default=5, show_default=True, type=int, help="Drop speakers with fewer."
)
@click.option(
    "--max-utterances",
    default=200,
    show_default=True,
    type=int,
    help="Cap per-speaker utterances. Use -1 to disable.",
)
@click.option(
    "--max-hours",
    default=None,
    type=float,
    help="Optional total-hour budget; randomly subsamples to fit.",
)
@click.option(
    "--speaker-key",
    default="FileName,Speaker",
    show_default=True,
    help="Comma-separated CSV columns that identify one speaker (SADA IDs are per file).",
)
@click.option(
    "--exclude-shows",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="File with one ShowName per line to leave out (reserved for the hold-out set).",
)
def prepare_sada(
    csv_path: Path,
    audio_dir: Path,
    out_dir: Path,
    dialect: str,
    environments: str,
    genders: str,
    min_utterances: int,
    max_utterances: int,
    max_hours: float | None,
    speaker_key: str,
    exclude_shows: Path | None,
) -> None:
    """Segment SADA audio and emit LJSpeech-style metadata."""
    from arabic_tts.data.holdout import read_show_list
    from arabic_tts.data.sada import prepare_split

    env_tuple = tuple(e for e in environments.split(",") if e) or None
    gender_tuple = tuple(g for g in genders.split(",") if g) or None
    cap = None if max_utterances < 0 else max_utterances

    meta = prepare_split(
        csv_path,
        source_audio_dir=audio_dir,
        out_dir=out_dir,
        dialect=dialect,
        environments=env_tuple,
        genders=gender_tuple,
        min_utterances_per_speaker=min_utterances,
        max_utterances_per_speaker=cap,
        max_hours=max_hours,
        speaker_key_columns=_columns(speaker_key),
        exclude_shows=read_show_list(exclude_shows) if exclude_shows else None,
    )
    rows = [r for r in meta.read_text(encoding="utf-8").splitlines() if r]
    click.echo(
        f"Wrote {meta}: {len(rows)} utterances, {len({r.rsplit('|', 1)[1] for r in rows})} "
        "speaker labels"
    )
    ref = out_dir / "reference.txt"
    if ref.is_file():
        click.echo(f"Reference clip: {out_dir / ref.read_text().strip()}")


def _columns(value: str) -> tuple[str, ...]:
    cols = tuple(c.strip() for c in value.split(",") if c.strip())
    if not cols:
        raise click.BadParameter("needs at least one column name")
    return cols


@main.command("plan-holdout-shows")
@click.option(
    "--csv",
    "csv_paths",
    multiple=True,
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="SADA CSVs to pool (train.csv must be one: its hours define the cost).",
)
@click.option("--out", "out_path", required=True, type=click.Path(path_type=Path))
@click.option("--min-targets", default=100, show_default=True, type=int)
@click.option("--min-shows", default=2, show_default=True, type=int)
@click.option("--dialect", default="Najdi", show_default=True)
@click.option("--environments", default="Clean", show_default=True)
@click.option("--genders", default="male,female", show_default=True)
def plan_holdout_shows_cmd(
    csv_paths: tuple[Path, ...],
    out_path: Path,
    min_targets: int,
    min_shows: int,
    dialect: str,
    environments: str,
    genders: str,
) -> None:
    """Pick whole shows to reserve for the hold-out set (fewest training hours first)."""
    from arabic_tts.data.holdout import load_pool, plan_holdout_shows

    pool = load_pool(
        list(csv_paths),
        dialect=dialect,
        environments=_split_list(environments),
        genders=_split_list(genders),
    )
    shows, table = plan_holdout_shows(pool, min_targets=min_targets, min_shows=min_shows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(shows) + "\n", encoding="utf-8")
    table.to_csv(out_path.with_suffix(".table.csv"), index=False)
    click.echo(table.to_string(index=False))
    chosen = table[table["chosen"]]
    click.echo(
        f"Reserved {len(shows)} shows → {out_path}: {chosen['targets'].sum():.0f} targets, "
        f"{chosen['train_hours'].sum():.2f} h of filtered train audio removed"
    )


def _split_list(value: str) -> tuple[str, ...] | None:
    return tuple(v for v in value.split(",") if v) or None


@main.command("make-holdout")
@click.option(
    "--csv",
    "csv_paths",
    multiple=True,
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="SADA CSVs to draw from (repeatable); only rows of --shows are used.",
)
@click.option("--audio-dir", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", "out_dir", required=True, type=click.Path(path_type=Path))
@click.option(
    "--shows",
    "shows_file",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Reserved shows (from plan-holdout-shows), excluded from train/eval prep.",
)
@click.option(
    "--exclude-manifest",
    "exclude_manifests",
    multiple=True,
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="metadata.csv of train and eval splits; their shows and speakers must not appear.",
)
@click.option("-n", "--n-utterances", default=100, show_default=True, type=int)
@click.option("--dialect", default="Najdi", show_default=True)
@click.option("--environments", default="Clean", show_default=True)
@click.option("--genders", default="male,female", show_default=True)
@click.option("--speaker-key", default="FileName,Speaker", show_default=True)
@click.option("--seed", default=0, show_default=True, type=int)
def make_holdout(
    csv_paths: tuple[Path, ...],
    audio_dir: Path,
    out_dir: Path,
    shows_file: Path,
    exclude_manifests: tuple[Path, ...],
    n_utterances: int,
    dialect: str,
    environments: str,
    genders: str,
    speaker_key: str,
    seed: int,
) -> None:
    """Build the show-disjoint benchmark set (target + same-speaker reference clip)."""
    from arabic_tts.data.holdout import prepare_holdout, read_holdout, read_show_list

    path = prepare_holdout(
        list(csv_paths),
        source_audio_dir=audio_dir,
        out_dir=out_dir,
        shows=read_show_list(shows_file),
        exclude_manifests=list(exclude_manifests),
        n_utterances=n_utterances,
        dialect=dialect,
        environments=_split_list(environments),
        genders=_split_list(genders),
        speaker_key_columns=_columns(speaker_key),
        seed=seed,
    )
    items = read_holdout(path)
    hours = sum(it.target_seconds for it in items) / 3600
    click.echo(
        f"Wrote {path}: {len(items)} utterances, {len({it.speaker for it in items})} "
        f"speaker labels, {hours:.3f} h of targets"
    )


@main.command("benchmark")
@click.option(
    "--holdout", "holdout_csv", required=True, type=click.Path(exists=True, path_type=Path)
)
@click.option("--out", "out_dir", required=True, type=click.Path(path_type=Path))
@click.option(
    "--base-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Base XTTS v2 assets (config.json, model.pth, vocab.json). Default: TTS_HOME.",
)
@click.option(
    "--finetuned-checkpoint",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Trainer checkpoint, e.g. runs/<run>/best_model.pth. Omit to benchmark base only.",
)
@click.option("--skip-base", is_flag=True, default=False)
@click.option("--limit", default=None, type=int, help="Only the first N hold-out items.")
@click.option("--seed", default=0, show_default=True, type=int)
@click.option("--temperature", default=0.7, show_default=True, type=float)
@click.option("--warmup", default=2, show_default=True, type=int)
@click.option("--whisper-model", default="openai/whisper-large-v3", show_default=True)
@click.option("--speaker-model", default="microsoft/wavlm-base-plus-sv", show_default=True)
def benchmark(
    holdout_csv: Path,
    out_dir: Path,
    base_dir: Path | None,
    finetuned_checkpoint: Path | None,
    skip_base: bool,
    limit: int | None,
    seed: int,
    temperature: float,
    warmup: int,
    whisper_model: str,
    speaker_model: str,
) -> None:
    """Base vs fine-tuned XTTS v2: WER/CER (Whisper), speaker similarity, RTF."""
    from arabic_tts.eval.benchmark import render_markdown, run_benchmark
    from arabic_tts.eval.models import SpeakerEncoder, WhisperASR, XTTSSynthesizer

    base_dir = base_dir or default_xtts_dir()
    systems = {}
    if not skip_base:
        systems["base"] = lambda: XTTSSynthesizer(base_dir, temperature=temperature)
    if finetuned_checkpoint is not None:
        systems["finetuned"] = lambda: XTTSSynthesizer(
            base_dir, checkpoint_path=finetuned_checkpoint, temperature=temperature
        )
    if not systems:
        raise click.UsageError(
            "Nothing to benchmark: pass --finetuned-checkpoint or drop --skip-base."
        )

    summary = run_benchmark(
        holdout_csv,
        out_dir,
        systems=systems,
        transcriber=lambda: WhisperASR(whisper_model),
        embedder=lambda: SpeakerEncoder(speaker_model),
        seed=seed,
        limit=limit,
        warmup=warmup,
    )
    summary["config"].update(
        {
            "base_dir": str(base_dir),
            "finetuned_checkpoint": str(finetuned_checkpoint) if finetuned_checkpoint else None,
            "temperature": temperature,
            "whisper_model": whisper_model,
            "speaker_model": speaker_model,
        }
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    click.echo(render_markdown(summary))


@main.command("download-sada")
@click.option(
    "--dest",
    type=click.Path(path_type=Path),
    default=Path("data"),
    show_default=True,
    help="Where to put the Kaggle zip and the extracted dataset.",
)
@click.option("--force", is_flag=True, default=False, help="Re-download even if zip is present.")
def download_sada(dest: Path, force: bool) -> None:
    """Pull SADA 2022 from Kaggle and verify the layout."""
    from arabic_tts.data.kaggle_pull import KaggleNotConfiguredError, pull

    try:
        layout = pull(dest, force=force)
    except KaggleNotConfiguredError as e:
        raise click.ClickException(str(e)) from e
    root = layout.pop("__root__")
    click.echo(f"SADA root: {root}")
    for name, path in sorted(layout.items()):
        click.echo(f"  {name}: {path}")


@main.command("inspect-sada")
@click.option("--csv", "csv_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--dialect", default=None, help="Restrict the report to a single dialect.")
def inspect_sada(csv_path: Path, dialect: str | None) -> None:
    """Report hours by dialect/environment/gender + speaker counts for a split."""
    from arabic_tts.data.inspect import summarize

    report = summarize(csv_path, dialect=dialect)
    click.echo(report.render())


@main.command("download-xtts")
@click.option(
    "--dest",
    type=click.Path(path_type=Path),
    default=None,
    help="Override default XTTS download directory.",
)
def download_xtts(dest: Path | None) -> None:
    """Fetch the base XTTS v2 checkpoint + config."""
    from arabic_tts.training.finetune import ensure_base_assets

    dest = dest or default_xtts_dir()
    assets = ensure_base_assets(dest)
    for k, v in assets.items():
        click.echo(f"{k}: {v}")


@main.command("train")
@click.option(
    "--dataset", "dataset_path", required=True, type=click.Path(exists=True, path_type=Path)
)
@click.option("--out", "output_path", required=True, type=click.Path(path_type=Path))
@click.option(
    "--eval-dataset",
    "eval_dataset_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Prepared split for evaluation (e.g. from valid.csv). Default: random 1% of --dataset.",
)
@click.option(
    "--base-dir",
    "base_assets_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Base XTTS v2 assets to fine-tune from (downloaded if missing). Default: TTS_HOME.",
)
@click.option("--batch-size", default=2, show_default=True, type=int)
@click.option("--grad-accum", default=32, show_default=True, type=int)
@click.option("--epochs", default=10, show_default=True, type=int)
@click.option("--run-name", default="xtts_sada_najdi", show_default=True)
@click.option(
    "--smoke",
    is_flag=True,
    default=False,
    help="Tiny config (1 epoch, batch 1) to validate the full pipeline end-to-end.",
)
@click.option(
    "--resume",
    "restore_path",
    default=None,
    help="Pass a checkpoint path or `latest` to auto-discover the most recent.",
)
@click.option(
    "--reference-wav",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Speaker reference for the periodic test_sentences synthesis.",
)
def train(
    dataset_path: Path,
    output_path: Path,
    eval_dataset_path: Path | None,
    base_assets_dir: Path | None,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    run_name: str,
    smoke: bool,
    restore_path: str | None,
    reference_wav: Path | None,
) -> None:
    """Fine-tune XTTS v2 on the prepared dataset."""
    from arabic_tts.training.finetune import TrainArgs, run

    restore = Path(restore_path) if restore_path else None
    args = TrainArgs(
        dataset_path=dataset_path,
        output_path=output_path,
        batch_size=batch_size,
        grad_acumm_steps=grad_accum,
        num_epochs=epochs,
        run_name=run_name,
        smoke=smoke,
        restore_path=restore,
        reference_wav=reference_wav,
        meta_file_val=str(eval_dataset_path / "metadata.csv") if eval_dataset_path else None,
        base_assets_dir=base_assets_dir or default_xtts_dir(),
    )
    run(args)


@main.command("serve")
@click.option(
    "--model-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to an XTTS checkpoint directory (base or fine-tuned).",
)
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=7860, show_default=True, type=int)
@click.option("--share", is_flag=True, default=False)
def serve(model_dir: Path | None, host: str, port: int, share: bool) -> None:
    """Launch the Gradio voice-cloning demo."""
    from arabic_tts.inference.gradio_app import launch

    launch(model_dir, server_name=host, server_port=port, share=share)


@main.command("synth")
@click.option("--text", required=True)
@click.option("--speaker-wav", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--out", "out_path", required=True, type=click.Path(path_type=Path))
@click.option("--model-dir", type=click.Path(path_type=Path), default=None)
@click.option("--language", default="ar", show_default=True)
def synth(
    text: str, speaker_wav: Path, out_path: Path, model_dir: Path | None, language: str
) -> None:
    """One-shot CLI synthesis to a wav file."""
    import soundfile as sf

    from arabic_tts.data.text import normalize_arabic
    from arabic_tts.inference import model as xtts

    handle = xtts.load_xtts(model_dir)
    if language == "ar":
        text = normalize_arabic(text)
    wav = xtts.synthesize(handle, text, speaker_wav, language=language)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # XTTS v2 outputs 24 kHz audio; take the rate from the loaded model.
    sf.write(str(out_path), wav, handle.sample_rate)
    click.echo(f"Wrote {out_path} ({handle.sample_rate} Hz)")


if __name__ == "__main__":
    main()
