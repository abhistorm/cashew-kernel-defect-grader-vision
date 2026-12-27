"""Command-line interface.

Examples:
    python -m cashew_grader.cli experiment
    python -m cashew_grader.cli grade --seed 123 --lighting normal
    python -m cashew_grader.cli grade --seed 123 --lighting shift
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .evaluation import build_dataset, extract_tray
from .experiment import run_experiment
from .features import FEATURE_NAMES
from .mlp import MLPGrader, class_weights
from .renderer import GRADES, render_dataset, render_tray


def _train_quick(epochs: int = 60) -> MLPGrader:
    trays = render_dataset(90, 10_000, lighting="normal")
    x, y, _records = build_dataset(trays)
    model = MLPGrader(n_features=len(FEATURE_NAMES), n_classes=len(GRADES))
    model.fit(x, y, epochs=epochs,
              class_weights=class_weights(y, len(GRADES)))
    return model


def grade_tray(seed: int, lighting: str = "normal",
               model: MLPGrader | None = None) -> dict:
    """Grade one freshly rendered synthetic tray; returns counts + detail."""
    model = model or _train_quick()
    tray = render_tray(seed, lighting=lighting)
    x, y, components, _matched = extract_tray(tray)
    pred = model.predict(x).tolist() if len(x) else []
    counts = Counter(GRADES[p] for p in pred)
    return {
        "seed": seed, "lighting": lighting, "synthetic": True,
        "truth_counts": tray.grade_counts,
        "predicted_counts": {g: int(counts.get(g, 0)) for g in GRADES},
        "kernels_detected": len(components),
        "kernels_truth": len(tray.kernels),
        "per_kernel": [
            {"predicted": GRADES[p],
             "true": GRADES[t] if t >= 0 else None}
            for p, t in zip(pred, y.tolist())
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cashew-grader",
        description="Synthetic cashew kernel defect grader (vision, from scratch).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("experiment", help="run full experiment, write results + figures")
    grade = sub.add_parser("grade", help="grade one synthetic tray")
    grade.add_argument("--seed", type=int, default=123)
    grade.add_argument("--lighting", choices=["normal", "shift", "bright_cool"],
                       default="normal")
    args = parser.parse_args(argv)
    if args.command == "experiment":
        results = run_experiment(Path(__file__).resolve().parent.parent)
        print(json.dumps({
            "test_mlp_accuracy": results["test"]["mlp"]["accuracy"],
            "test_baseline_accuracy": results["test"]["rule_baseline"]["accuracy"],
            "lighting_shift_mlp_accuracy":
                results["lighting_shift"]["mlp"]["accuracy"],
        }, indent=2))
    else:
        print(json.dumps(grade_tray(args.seed, args.lighting), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
