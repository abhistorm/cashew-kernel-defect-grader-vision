import numpy as np

from cashew_grader import baseline
from cashew_grader.cli import grade_tray, main
from cashew_grader.evaluation import (
    build_dataset, classification_metrics, confusion_matrix, count_metrics,
    detection_stats,
)
from cashew_grader.features import FEATURE_NAMES
from cashew_grader.renderer import GRADES, render_dataset


def _row(**overrides):
    row = np.zeros(len(FEATURE_NAMES))
    defaults = {"area": 750, "rel_luma": 3.2, "red_blue_ratio": 1.3,
                "hole_fraction": 0.0,
                "very_dark_fraction": 0.0, "texture_grad_rel": 0.05,
                "compactness": 1.8}
    defaults.update(overrides)
    for name, value in defaults.items():
        row[FEATURE_NAMES.index(name)] = value
    return row


def test_baseline_whole_white():
    assert baseline.predict_one(_row()) == GRADES.index("whole_white")


def test_baseline_scorched():
    row = _row(rel_luma=1.7, red_blue_ratio=2.4)
    assert baseline.predict_one(row) == GRADES.index("scorched")


def test_baseline_insect():
    row = _row(hole_fraction=0.06, very_dark_fraction=0.05)
    assert baseline.predict_one(row) == GRADES.index("insect_damaged")


def test_baseline_split():
    row = _row(area=380, rel_luma=3.1)
    assert baseline.predict_one(row) == GRADES.index("split_broken")


def test_baseline_shrivelled():
    row = _row(area=560, rel_luma=2.7, texture_grad_rel=0.16, compactness=3.0)
    assert baseline.predict_one(row) == GRADES.index("shrivelled")


def test_baseline_batch_shape():
    preds = baseline.predict(np.stack([_row(), _row(rel_luma=1.7, red_blue_ratio=2.4)]))
    assert preds.shape == (2,)


def test_confusion_matrix_counts():
    cm = confusion_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]))
    assert cm[0, 0] == 1 and cm[0, 1] == 1 and cm[1, 1] == 1
    assert cm.sum() == 3


def test_classification_metrics_perfect():
    y = np.array([0, 1, 2, 3, 4] * 4)
    metrics = classification_metrics(y, y)
    assert metrics["accuracy"] == 1.0 and metrics["macro_f1"] == 1.0
    assert metrics["n_kernels"] == 20


def test_classification_metrics_all_wrong():
    y = np.zeros(10, dtype=int)
    metrics = classification_metrics(y, np.ones(10, dtype=int))
    assert metrics["accuracy"] == 0.0
    assert metrics["per_grade"]["whole_white"]["recall"] == 0.0


def test_detection_and_count_metrics_on_real_pipeline():
    trays = render_dataset(4, 900)
    _x, _y, records = build_dataset(trays)
    stats = detection_stats(records)
    assert stats["truth_kernels"] == 64
    assert stats["detection_rate"] > 0.85
    counts = count_metrics(records, baseline.predict)
    assert counts["n_trays"] == 4
    assert set(counts["count_mae_per_grade"]) == set(GRADES)
    assert counts["count_mae_total_per_tray"] >= 0


def test_grade_tray_cli_helper():
    # Train on a small model via the helper's default path is slow; instead
    # verify structure with a tiny pre-trained model.
    from cashew_grader.mlp import MLPGrader
    x, y, _records = build_dataset(render_dataset(12, 10_000))
    model = MLPGrader(len(FEATURE_NAMES), len(GRADES), hidden=(32, 16))
    model.fit(x, y, epochs=25)
    result = grade_tray(123, "normal", model=model)
    assert result["synthetic"] is True
    assert sum(result["truth_counts"].values()) == 16
    assert sum(result["predicted_counts"].values()) == result["kernels_detected"]
    assert len(result["per_kernel"]) == result["kernels_detected"]


def test_cli_grade_command_runs(capsys, monkeypatch):
    from cashew_grader import cli
    from cashew_grader.mlp import MLPGrader
    x, y, _records = build_dataset(render_dataset(12, 10_000))
    small = MLPGrader(len(FEATURE_NAMES), len(GRADES), hidden=(32, 16)).fit(x, y, epochs=20)
    monkeypatch.setattr(cli, "_train_quick", lambda epochs=60: small)
    assert main(["grade", "--seed", "5"]) == 0
    out = capsys.readouterr().out
    assert "predicted_counts" in out and "truth_counts" in out
