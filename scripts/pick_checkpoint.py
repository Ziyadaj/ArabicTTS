#!/usr/bin/env python
"""Pick checkpoints from trainer run directories.

--resume-from DIR   print the checkpoint with the highest global step in DIR
                    (checkpoint_<step>.pth or best_model_<step>.pth)
--best DIR [DIR..]  print the best_model.pth with the lowest eval loss across
                    the given run dirs (e.g. both legs of a resumed run)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

STEP_RE = re.compile(r"^(?:checkpoint|best_model)_(\d+)\.pth$")


def latest_step_checkpoint(run_dir: Path) -> Path:
    found = [(int(m.group(1)), p) for p in run_dir.glob("*.pth") if (m := STEP_RE.match(p.name))]
    if not found:
        raise FileNotFoundError(f"No step checkpoints in {run_dir}")
    return max(found)[1]


def eval_loss(path: Path) -> float:
    import torch

    ck = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
    loss = ck.get("model_loss") or {}
    value = loss.get("eval_loss") if isinstance(loss, dict) else None
    if value is None:
        raise ValueError(f"{path} has no eval_loss")
    return float(value)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--resume-from", type=Path)
    g.add_argument("--best", type=Path, nargs="+")
    args = ap.parse_args()
    if args.resume_from:
        print(latest_step_checkpoint(args.resume_from))
        return
    scored = []
    for d in args.best:
        p = d / "best_model.pth"
        loss = eval_loss(p)
        print(f"{p}\teval_loss={loss:.6f}", file=sys.stderr)
        scored.append((loss, str(p)))
    print(min(scored)[1])


if __name__ == "__main__":
    main()
