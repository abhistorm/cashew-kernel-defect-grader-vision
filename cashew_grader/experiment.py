"""End-to-end experiment: render, segment, train MLP, compare with the
rule baseline on tray-disjoint test trays and a lighting-shift set.
Writes results.json and three figures from the actual run data.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import baseline
from .evaluation import (build_dataset, classification_metrics,
                         count_metrics, detection_stats, extract_tray)
from .features import FEATURE_NAMES
from .mlp import MLPGrader, class_weights
from .renderer import GRADES, render_dataset, render_tray
from .segmentation import segment_kernels

# Disjoint seed ranges => tray-disjoint splits (no tray, background or
# lighting draw is shared between train / val / test / shift).
SPLITS = {
    "train": (90, 10_000, "normal"),
    "val": (30, 20_000, "normal"),
    "test": (40, 30_000, "normal"),
    "lighting_shift": (40, 40_000, "shift"),
}

GRADE_COLOURS = {
    "whole_white": "#e8d8a8", "scorched": "#a05a2c",
    "shrivelled": "#c9a86a", "split_broken": "#7fb3d5",
    "insect_damaged": "#c0392b",
}


def run_experiment(out_dir: Path | None = None, epochs: int = 60,
                   splits: dict | None = None, verbose: bool = True) -> dict:
    root = out_dir or Path(__file__).resolve().parent.parent
    splits = splits or SPLITS
    data = {}
    for name, (n, seed0, lighting) in splits.items():
        trays = render_dataset(n, seed0, lighting=lighting)
        x, y, records = build_dataset(trays)
        data[name] = {"trays": trays, "x": x, "y": y, "records": records}
        if verbose:
            print(f"{name}: {n} trays, {len(y)} matched kernels, "
                  f"detection {detection_stats(records)}")

    model = MLPGrader(n_features=len(FEATURE_NAMES), n_classes=len(GRADES))
    model.fit(data["train"]["x"], data["train"]["y"], epochs=epochs,
              class_weights=class_weights(data["train"]["y"], len(GRADES)))

    results: dict = {
        "synthetic_data": True,
        "note": "All trays are procedurally rendered; no real cashew photos.",
        "splits": {k: {"n_trays": v[0], "seed_start": v[1], "lighting": v[2]}
                   for k, v in splits.items()},
        "features": FEATURE_NAMES,
        "train_loss_first": round(model.history_[0], 4),
        "train_loss_last": round(model.history_[-1], 4),
    }
    for name in ("val", "test", "lighting_shift"):
        d = data[name]
        mlp_pred = model.predict(d["x"])
        base_pred = baseline.predict(d["x"])
        results[name] = {
            "detection": detection_stats(d["records"]),
            "mlp": classification_metrics(d["y"], mlp_pred),
            "rule_baseline": classification_metrics(d["y"], base_pred),
            "mlp_counts": count_metrics(d["records"], model.predict),
            "rule_baseline_counts": count_metrics(d["records"], baseline.predict),
        }
        if verbose:
            print(f"{name}: MLP acc {results[name]['mlp']['accuracy']:.4f} "
                  f"macroF1 {results[name]['mlp']['macro_f1']:.4f} | "
                  f"baseline acc {results[name]['rule_baseline']['accuracy']:.4f} "
                  f"macroF1 {results[name]['rule_baseline']['macro_f1']:.4f} | "
                  f"count MAE/tray MLP "
                  f"{results[name]['mlp_counts']['count_mae_total_per_tray']} vs "
                  f"baseline {results[name]['rule_baseline_counts']['count_mae_total_per_tray']}")

    img_dir = root / "docs" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    _figure_sample_tray(model, img_dir / "sample_tray_segmentation.png")
    _figure_confusion(results, img_dir / "confusion_matrix.png")
    _figure_f1_counts(results, img_dir / "per_grade_f1_count_error.png")
    (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def _figure_sample_tray(model: MLPGrader, path: Path) -> None:
    tray = render_tray(30_000, lighting="normal")  # a held-out test tray
    x, y, components, _matched = extract_tray(tray)
    pred = model.predict(x) if len(x) else np.zeros(0, dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    axes[0].imshow(tray.image)
    axes[0].set_title("Synthetic cashew tray (held-out test seed)")
    axes[0].axis("off")
    axes[1].imshow(tray.image)
    for comp, p, t in zip(components, pred.tolist(), y.tolist()):
        colour = GRADE_COLOURS[GRADES[p]]
        edge = comp.mask & ~np.roll(comp.mask, 1, axis=0)
        ys, xs = np.nonzero(edge)
        axes[1].scatter(xs, ys, s=1.2, c=colour)
        label = GRADES[p].replace("_", " ")
        if t >= 0 and t != p:
            label += f"\n(true: {GRADES[t].replace('_', ' ')})"
        axes[1].annotate(label, (comp.centroid[1], comp.centroid[0]),
                         fontsize=5.5, color="white", ha="center",
                         bbox=dict(facecolor="black", alpha=0.45, pad=1,
                                   edgecolor="none"))
    axes[1].set_title("Segmentation overlay + predicted grade")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _figure_confusion(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, key, title in [
            (axes[0], "test", "Test trays (normal lighting)"),
            (axes[1], "lighting_shift", "Lighting-shift trays (dim, warm)")]:
        cm = np.array(results[key]["mlp"]["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="YlOrBr", vmin=0, vmax=1)
        ax.set_xticks(range(len(GRADES)))
        ax.set_yticks(range(len(GRADES)))
        ax.set_xticklabels([g.replace("_", "\n") for g in GRADES], fontsize=7)
        ax.set_yticklabels([g.replace("_", " ") for g in GRADES], fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"MLP confusion — {title}")
        for i in range(len(GRADES)):
            for j in range(len(GRADES)):
                ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}",
                        ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _figure_f1_counts(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    xpos = np.arange(len(GRADES))
    width = 0.27
    for offset, (key, label) in enumerate([
            ("test", "MLP test"), ("lighting_shift", "MLP lighting shift")]):
        f1 = [results[key]["mlp"]["per_grade"][g]["f1"] for g in GRADES]
        axes[0].bar(xpos + (offset - 1) * width, f1, width, label=label)
    base_f1 = [results["test"]["rule_baseline"]["per_grade"][g]["f1"] for g in GRADES]
    axes[0].bar(xpos + width, base_f1, width, label="Rule baseline test")
    axes[0].set_xticks(xpos)
    axes[0].set_xticklabels([g.replace("_", "\n") for g in GRADES], fontsize=7)
    axes[0].set_ylabel("F1")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Per-grade F1")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    for offset, (key, label) in enumerate([
            ("test", "MLP test"), ("lighting_shift", "MLP lighting shift")]):
        mae = [results[key]["mlp_counts"]["count_mae_per_grade"][g] for g in GRADES]
        axes[1].bar(xpos + (offset - 1) * width, mae, width, label=label)
    base_mae = [results["test"]["rule_baseline_counts"]["count_mae_per_grade"][g]
                for g in GRADES]
    axes[1].bar(xpos + width, base_mae, width, label="Rule baseline test")
    axes[1].set_xticks(xpos)
    axes[1].set_xticklabels([g.replace("_", "\n") for g in GRADES], fontsize=7)
    axes[1].set_ylabel("count MAE per tray")
    axes[1].set_title("Per-grade count error (16 kernels / tray)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_experiment()
