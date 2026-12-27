import numpy as np

from cashew_grader.evaluation import build_dataset, extract_tray
from cashew_grader.features import FEATURE_NAMES, extract_features, feature_dict
from cashew_grader.mlp import MLPGrader, class_weights, softmax
from cashew_grader.renderer import GRADES, render_dataset, render_tray
from cashew_grader.segmentation import segment_kernels


def test_feature_vector_length_and_finite():
    tray = render_tray(11)
    comp = segment_kernels(tray.image)[0]
    values = extract_features(tray.image, comp)
    assert len(values) == len(FEATURE_NAMES) == 25
    assert np.all(np.isfinite(values))


def test_feature_dict_keys():
    tray = render_tray(12)
    values = extract_features(tray.image, segment_kernels(tray.image)[0])
    assert set(feature_dict(values)) == set(FEATURE_NAMES)


def test_relative_colour_features_present():
    tray = render_tray(13)
    f = feature_dict(extract_features(tray.image, segment_kernels(tray.image)[0]))
    # Kernels are brighter than the dark tray in every channel.
    assert f["rel_r"] > 1 and f["rel_g"] > 1 and f["rel_b"] > 1
    assert f["rel_saturation"] >= 0


def test_relative_colour_roughly_lighting_invariant():
    # Same seed, normal vs dim-warm shift: rel_luma should move far less
    # than raw brightness would.
    feats = {}
    for lighting in ("normal", "shift"):
        tray = render_tray(14, lighting=lighting)
        x, y, _c, _m = extract_tray(tray)
        feats[lighting] = x[y >= 0]
    idx = FEATURE_NAMES.index("rel_luma")
    ratio = feats["shift"][:, idx].mean() / feats["normal"][:, idx].mean()
    assert 0.75 < ratio < 1.3


def test_insect_kernels_have_more_holes():
    trays = render_dataset(10, 700)
    x, y, _records = build_dataset(trays)
    hi = FEATURE_NAMES.index("hole_fraction")
    insect = x[y == GRADES.index("insect_damaged"), hi].mean()
    whole = x[y == GRADES.index("whole_white"), hi].mean()
    assert insect > whole + 0.01


def test_split_kernels_smaller_than_whole():
    trays = render_dataset(10, 800)
    x, y, _records = build_dataset(trays)
    ai = FEATURE_NAMES.index("area")
    assert (x[y == GRADES.index("split_broken"), ai].mean()
            < x[y == GRADES.index("whole_white"), ai].mean())


def test_softmax_rows_sum_to_one():
    probs = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs > 0)


def _toy_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (5, 8))
    y = rng.integers(0, 5, n)
    x = centres[y] + rng.normal(0, 0.7, (n, 8))
    return x, y


def test_mlp_learns_toy_problem():
    x, y = _toy_data()
    model = MLPGrader(n_features=8, n_classes=5, hidden=(32,)).fit(x, y, epochs=40)
    assert (model.predict(x) == y).mean() > 0.9


def test_mlp_loss_decreases():
    x, y = _toy_data()
    model = MLPGrader(n_features=8, n_classes=5, hidden=(32,)).fit(x, y, epochs=30)
    assert model.history_[-1] < model.history_[0]


def test_mlp_predict_proba_shape():
    x, y = _toy_data()
    model = MLPGrader(n_features=8, n_classes=5, hidden=(16,)).fit(x, y, epochs=5)
    probs = model.predict_proba(x[:7])
    assert probs.shape == (7, 5)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_mlp_deterministic_with_same_seed():
    x, y = _toy_data()
    a = MLPGrader(8, 5, hidden=(16,), seed=3).fit(x, y, epochs=10, seed=5)
    b = MLPGrader(8, 5, hidden=(16,), seed=3).fit(x, y, epochs=10, seed=5)
    assert np.array_equal(a.predict(x), b.predict(x))


def test_class_weights_balance():
    y = np.array([0] * 90 + [1] * 10)
    w = class_weights(y, 2)
    assert w[1] > w[0]
    assert abs(w[0] * 90 - w[1] * 10) < 1e-9
