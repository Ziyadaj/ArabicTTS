#!/usr/bin/env python
"""Export training/eval loss curves from a run's TensorBoard events to PNG + CSV.

Usage: python scripts/plot_losses.py runs/xtts_najdi_01/<run_dir> --out runs/xtts_najdi_01/plots
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

TRAIN = ("loss", "loss_mel_ce", "loss_text_ce")


def load_scalars(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list[tuple[int, float]]] = {}
    for ev in sorted(run_dir.glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(ev), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            out.setdefault(tag, []).extend((e.step, e.value) for e in ea.Scalars(tag))
    return {k: sorted(v) for k, v in out.items()}


def smooth(values: list[float], window: int) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= window:
            acc -= values[i - window]
        out.append(acc / min(i + 1, window))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smooth", type=int, default=50, help="Moving-average window (points).")
    ap.add_argument(
        "--grad-accum",
        type=int,
        default=32,
        help="Gradient accumulation of the run. trainer 0.0.36 logs the *train* total "
        "`loss` divided by it (trainer.py: loss / grad_accum_steps); eval and the "
        "mel/text components are unscaled. The plot multiplies it back.",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scalars = load_scalars(args.run_dir)
    for tag in ("TrainIterStats/loss", "TrainEpochStats/avg_loss"):
        if tag in scalars:
            scalars[f"{tag}_rescaled"] = [(s, v * args.grad_accum) for s, v in scalars[tag]]

    with (args.out / "scalars.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "step", "value"])
        for tag, pts in scalars.items():
            w.writerows([tag, s, v] for s, v in pts)

    fig, axes = plt.subplots(1, len(TRAIN), figsize=(5 * len(TRAIN), 4))
    for ax, name in zip(axes, TRAIN, strict=True):
        rescale = name == "loss"
        tr = scalars.get(f"TrainIterStats/{name}{'_rescaled' if rescale else ''}", [])
        if tr:
            steps, vals = zip(*tr, strict=True)
            ax.plot(steps, vals, alpha=0.25, lw=0.7, label="train (per log step)")
            ax.plot(steps, smooth(list(vals), args.smooth), lw=1.5, label="train (smoothed)")
        ev = scalars.get(f"EvalStats/avg_{name}", [])
        if ev:
            steps, vals = zip(*ev, strict=True)
            ax.plot(steps, vals, "o-", lw=1.5, label="eval (per epoch)")
        ax.set_title(f"{name} (train x{args.grad_accum}, see note)" if rescale else name)
        ax.set_xlabel("global step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "loss_curves.png", dpi=130)
    print(f"Wrote {args.out / 'loss_curves.png'} and scalars.csv ({len(scalars)} tags)")
    for name in TRAIN:
        tags = [f"TrainIterStats/{name}", f"EvalStats/avg_{name}"]
        if name == "loss":
            tags.insert(1, "TrainIterStats/loss_rescaled")
        for tag in tags:
            if scalars.get(tag):
                step, val = scalars[tag][-1]
                print(f"last {tag}: {val:.4f} @ step {step}")


if __name__ == "__main__":
    main()
