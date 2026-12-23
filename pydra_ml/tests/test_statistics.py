"""Tests of the statistical corrections, most of them on simulated scores."""

import glob
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ..classifier import _resolve_defaults, gen_workflow, run_workflow
from ..report import (
    compute_pairwise_stats,
    corrected_interval,
    gen_report_shap_class,
    null_model_test,
    performance_table,
    permutation_test_pvalue,
)
from ..tasks import (
    _shuffle_labels,
    calc_metric,
    create_model,
    gen_splits,
    get_permutation_importance,
    get_shap,
    permuted_mean_score,
    train_test_kernel,
)

RATIO = 0.25
FOREST = ("sklearn.ensemble", "RandomForestClassifier", {"n_estimators": 10})


def scores_frame(data, null=None, metric="roc_auc_score"):
    rows = []
    for kind, scores in (("data", data), ("null", null or {})):
        for name, values in scores.items():
            rows += [
                dict(Classifier=name, type=kind, metric=metric, split=i, score=v)
                for i, v in enumerate(values)
            ]
    return pd.DataFrame(rows)


def simulated_scores(rng, mean, n_splits):
    """Split scores with the correlation that the correction assumes."""
    rho = RATIO / (1 + RATIO)
    shared = rng.normal(0, np.sqrt(rho))
    return mean + 0.05 * (shared + rng.normal(0, np.sqrt(1 - rho), n_splits))


def table(n=80, seed=0, effect=1.5):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % 2
    X = rng.normal(size=(n, 4))
    X[:, 0] += effect * y
    return X, y[:, None]


def test_undefined_score_does_not_make_a_model_significant():
    rng = np.random.RandomState(0)
    data, null = rng.normal(0.5, 0.05, (2, 49))
    before = permutation_test_pvalue(data.mean(), null)
    data[3] = np.nan
    df = scores_frame({"A": data}, {"A": null})
    _, pvalues, _ = compute_pairwise_stats(df, RATIO)
    assert pvalues[0, 0] == pytest.approx(before, abs=0.1)
    assert pvalues[0, 0] > 0.1
    assert np.isnan(permutation_test_pvalue(np.nan, null))
    # undefined null scores do not count as null scores below the mean
    assert permutation_test_pvalue(0.5, [0.6, 0.6, np.nan]) == 1.0
    assert np.isnan(permutation_test_pvalue(0.5, [0.6, np.nan, np.nan]))


def test_undefined_score_leaves_other_models_alone(tmp_path):
    good = np.linspace(0.6, 0.9, 20)
    bad = good.copy()
    bad[5:15] = np.nan
    with pytest.warns(UserWarning, match="undefined in 10 splits for A"):
        performance_table(
            scores_frame({"A": bad, "B": good}), f"{tmp_path}/", test_train_ratio=RATIO
        )
    (path,) = glob.glob(f"{tmp_path}/*/*all-splits*.csv")
    assert pd.read_csv(path)["B"].notna().sum() == 21  # 20 splits and the median
    (path,) = glob.glob(f"{tmp_path}/*/*corrected-ci*.csv")
    saved = pd.read_csv(path, index_col=0)
    assert list(saved.splits_used) == [10, 20]
    assert saved.loc["B", "mean"] == pytest.approx(good.mean(), abs=1e-4)


def test_revised_percentiles_leave_out_the_median_row(tmp_path):
    scores = np.array([0.0, 0.5, 1.0])
    found = {}
    for revised in (False, True):
        out = tmp_path / str(revised)
        out.mkdir()
        performance_table(
            scores_frame({"A": scores}), f"{out}/", 3, revised_statistics=revised
        )
        (path,) = glob.glob(f"{out}/*/*with-95interval*.csv")
        found[revised] = open(path).read()
    assert "0.025" in found[True] and "0.975" in found[True]
    assert "0.025" not in found[False]


def test_corrected_interval_covers_the_mean():
    rng = np.random.RandomState(1)
    hits = []
    for _ in range(1500):
        _, low, high = corrected_interval(simulated_scores(rng, 0.7, 20), RATIO)
        hits.append(low <= 0.7 <= high)
    assert 0.93 <= np.mean(hits) <= 0.97


def test_null_model_test_error_rate_and_power():
    rng = np.random.RandomState(2)

    def rejection_rate(gain):
        hits = []
        for _ in range(400):
            df = scores_frame(
                {"A": simulated_scores(rng, 0.5 + gain, 20)},
                {"A": simulated_scores(rng, 0.5, 20)},
            )
            hits.append(null_model_test(df, RATIO).pvalue["A"] <= 0.05)
        return np.mean(hits)

    assert rejection_rate(0) <= 0.08
    assert rejection_rate(0.15) >= 0.9


def test_null_model_test_direction():
    rng = np.random.RandomState(3)
    low, high = rng.normal(0.1, 0.01, 20), rng.normal(0.3, 0.01, 20)
    loss = scores_frame({"A": low}, {"A": high}, "brier_score_loss")
    assert null_model_test(loss, RATIO, "brier_score_loss").pvalue["A"] < 0.01
    assert null_model_test(loss, RATIO, "roc_auc_score").pvalue["A"] > 0.99
    assert np.isnan(null_model_test(scores_frame({"A": low}), RATIO).pvalue["A"])


def test_revised_holm_counts_each_pair_once():
    rng = np.random.RandomState(4)
    base = rng.normal(0.7, 0.05, 20)
    df = scores_frame(
        {"A": base, "B": base + rng.normal(0.02, 0.03, 20)},
        {"A": base - 0.2, "B": base - 0.2},
    )
    _, raw, default = compute_pairwise_stats(df, RATIO)
    assert default[0, 1] == pytest.approx(min(1, 2 * raw[0, 1]))
    _, raw, revised = compute_pairwise_stats(df, RATIO, revised_statistics=True)
    # with two models there is one comparison, so nothing to adjust
    assert revised[0, 1] == revised[1, 0] == pytest.approx(raw[0, 1])
    expected = null_model_test(df, RATIO)
    assert np.allclose(np.diag(raw), expected.pvalue)
    assert np.allclose(np.diag(revised), expected.adjusted_pvalue)


def test_unset_seeds_are_repeatable():
    X, y = table()
    splits, _, _ = gen_splits(2, 0.25, X, y, list(range(len(y))))
    runs = []
    for noise in (1, 2):
        np.random.seed(noise)
        output, model = train_test_kernel(X, y, splits, 1, FOREST, False)
        importance = get_permutation_importance(X, y, permute=False, model=model)
        shaps = get_shap(X, False, model, gen_shap=True, nsamples=10, l1_reg=0)
        final = create_model(X, y, FOREST, False)[1].predict_proba(X)
        runs.append((output[2], importance, shaps, final))
    for first, second in zip(*runs):
        assert np.array_equal(first, second)
    given = (*FOREST[:2], {"n_estimators": 10, "random_state": 7})
    _, (pipe, _, _) = train_test_kernel(X, y, splits, 1, given, False)
    assert pipe.steps[-1][1].random_state == 7


def oversampled_neighbors():
    grid = {"n_neighbors": [1, 25]}
    return [
        ["imblearn.over_sampling", "RandomOverSampler"],
        ["sklearn.neighbors", "KNeighborsClassifier", {}, grid],
    ]


def test_tuning_after_oversampling():
    # Copies of a row on both sides of an inner fold make one neighbor look best.
    rng = np.random.RandomState(0)
    y = (np.arange(200) % 8 == 0).astype(int)
    X = rng.normal(size=(200, 4)) + 0.8 * y[:, None]
    split = [(np.arange(150), np.arange(150, 200))]
    args = (X, y[:, None], split, 0, oversampled_neighbors(), False)
    with pytest.warns(UserWarning, match="runs after a resampling step"):
        _, (pipe, _, _) = train_test_kernel(*args)
    assert pipe.steps[-1][1].best_params_ == {"n_neighbors": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, (pipe, _, _) = train_test_kernel(*args, revised_statistics=True)
    assert pipe.steps[-1][1].n_neighbors == 25


def test_revised_tuning_keeps_groups_together():
    rng = np.random.RandomState(0)
    groups = np.repeat(np.arange(40), 5)
    y = rng.randint(0, 2, 40)[groups]
    X = rng.normal(size=(40, 4))[groups] + rng.normal(0, 0.01, (200, 4))
    split = [(np.arange(200), np.arange(200))]
    seen = []

    from sklearn import model_selection

    original = model_selection.GridSearchCV.fit

    def spy(self, X, y=None, **params):
        seen.append(self.cv)
        return original(self, X, y, **params)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_selection.GridSearchCV, "fit", spy)
        train_test_kernel(
            X,
            y[:, None],
            split,
            0,
            oversampled_neighbors(),
            False,
            groups=groups,
            revised_statistics=True,
        )
    (folds,) = seen
    assert len(folds) == 5
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])


def test_revised_auc_uses_decision_function():
    from sklearn.metrics import roc_auc_score

    X, y = table()
    splits, _, _ = gen_splits(1, 0.4, X, y, list(range(len(y))))
    clf = ("sklearn.svm", "SVC", {})
    default, _ = train_test_kernel(X, y, splits, 0, clf, False)
    with pytest.warns(UserWarning, match="hard predicted labels"):
        (from_labels,), _ = calc_metric(default, ["roc_auc_score"])
    assert from_labels == roc_auc_score(default[0], default[1])
    revised, _ = train_test_kernel(X, y, splits, 0, clf, False, revised_statistics=True)
    (from_scores,), _ = calc_metric(revised, ["roc_auc_score"])
    assert from_scores == roc_auc_score(revised[0], revised[3])
    assert from_scores != from_labels


def test_shap_quadrants_accept_other_labels(tmp_path):
    y_true, y_pred = np.array([2, 2, 1, 1]), np.array([2, 1, 1, 2])
    result = SimpleNamespace(
        output=SimpleNamespace(
            feature_names=["a", "b"],
            output=[(y_true, y_pred, None)] * 2,
            shaps=[np.arange(8.0).reshape(4, 2)] * 2,
            score=[[0.5]] * 2,
        )
    )
    params = {"ml_wf.clf_info": FOREST, "ml_wf.permute": False}
    gen_report_shap_class([(params, result)], f"{tmp_path}/", plot_top_n_shap=1.0)
    (path,) = glob.glob(f"{tmp_path}/shap-*/*indexes*.pkl")
    with open(path, "rb") as fp:
        ((first, _),) = pickle.load(fp).values()
    assert first == {"tp": [0], "fn": [1], "tn": [2], "fp": [3]}


def test_mostly_undefined_scores_give_no_result():
    rng = np.random.RandomState(5)
    mostly = np.where(np.arange(20) < 11, np.nan, rng.normal(0.8, 0.01, 20))
    df = scores_frame(
        {"A": mostly, "B": rng.normal(0.6, 0.01, 20)},
        {"A": rng.normal(0.5, 0.01, 20), "B": rng.normal(0.5, 0.01, 20)},
    )
    for revised in (False, True):
        _, pvalues, _ = compute_pairwise_stats(df, RATIO, revised_statistics=revised)
        assert np.isnan(pvalues[0]).all()
        assert pvalues[1, 1] < 0.05
    assert np.isnan(corrected_interval(mostly, RATIO)).all()


def test_stratified_splits():
    y = (np.arange(100) < 10).astype(int)
    X = np.zeros((100, 1))
    plain, _, _ = gen_splits(50, 0.2, X, y, list(range(100)))
    assert any(y[test].sum() == 0 for _, test in plain)
    splits, _, ratio = gen_splits(50, 0.2, X, y, list(range(100)), stratify=True)
    assert {y[test].sum() for _, test in splits} == {2}
    assert ratio == pytest.approx(0.25)
    with pytest.raises(ValueError, match="target with classes"):
        gen_splits(2, 0.2, X, np.random.normal(size=100), stratify=True)


def test_stratified_splits_of_uneven_groups():
    # StratifiedGroupKFold would return almost the same groups in every split.
    rng = np.random.RandomState(0)
    groups = np.repeat(np.arange(40), rng.randint(1, 30, 40))
    order = rng.permutation(len(groups))
    groups = groups[order]
    y = (groups < 10).astype(int)
    X = np.zeros((len(y), 1))
    splits, _, _ = gen_splits(50, 0.2, X, y, groups, stratify=True)
    times_tested = np.zeros(40)
    for train, test in splits:
        tested = np.unique(groups[test])
        assert not set(groups[train]) & set(tested)
        assert np.array_equal(np.sort(np.r_[train, test]), np.arange(len(y)))
        assert (tested < 10).sum() == 2 and len(tested) == 8
        times_tested[tested] += 1
    assert times_tested.min() >= 2 and times_tested.max() <= 22


def test_stratify_auto_falls_back():
    groups = np.repeat(np.arange(20), 2)
    y = np.arange(40) % 2
    X = np.zeros((40, 1))
    with pytest.raises(ValueError, match="one label per group"):
        gen_splits(3, 0.2, X, y, groups, stratify=True)
    with pytest.warns(UserWarning, match="not stratified"):
        found, _, _ = gen_splits(3, 0.2, X, y, groups, stratify="auto")
    plain, _, _ = gen_splits(3, 0.2, X, y, groups)
    for a, b in zip(found, plain):
        assert np.array_equal(a[1], b[1])


def test_defaults(tmp_path):
    path = tmp_path / "table.csv"
    pd.DataFrame(
        {"a": range(8), "y": [0, 1] * 4, "same": [0, 1] * 4, "mixed": [0, 0, 1, 1] * 2}
    ).to_csv(path, index=False)

    def settle(**changes):
        inputs = {
            "filename": str(path),
            "target_vars": ["y"],
            "clf_info": [FOREST],
            "permute": [True, False],
            "n_splits": 2,
            **changes,
        }
        return _resolve_defaults(inputs)

    found = settle()
    assert found["revised_statistics"] is True
    assert (found["stratify"], found["n_permutations"]) == ("auto", 1000)
    assert settle(group_var="same")["n_permutations"] == 1000
    assert settle(permute=[False])["n_permutations"] == 0
    assert settle(n_permutations=5, permute=[False])["n_permutations"] == 5
    with pytest.warns(UserWarning, match="varies within groups"):
        assert settle(group_var="mixed")["n_permutations"] == 0
    assert settle(group_var="mixed", n_permutations=5)["n_permutations"] == 5
    regression = [("sklearn.linear_model", "Ridge", {})]
    assert settle(clf_info=regression)["stratify"] is False


@pytest.mark.parametrize("n_classes", [2, 3])
def test_probability_metrics(n_classes):
    from sklearn import metrics

    names = [
        "roc_auc_score",
        "average_precision_score",
        "log_loss",
        "brier_score_loss",
        "top_k_accuracy_score",
    ]
    rng = np.random.RandomState(0)
    y = np.arange(120) % n_classes
    X = rng.normal(size=(120, 3)) + y[:, None]
    splits, _, _ = gen_splits(1, 0.3, X, y, list(range(120)), stratify=True)
    clf = ("sklearn.naive_bayes", "GaussianNB", {})
    output, model = train_test_kernel(X, y[:, None], splits, 0, clf, False)
    classes = model[0].classes_
    scores, _ = calc_metric(output, names, classes)
    truth, _, proba = output
    if n_classes == 2:
        assert scores == calc_metric(output, names)[0]
    else:
        each = [metrics.roc_auc_score(truth == c, proba[:, c]) for c in classes]
        assert scores[0] == pytest.approx(np.mean(each))
        each = [
            metrics.average_precision_score(truth == c, proba[:, c]) for c in classes
        ]
        assert scores[1] == pytest.approx(np.mean(each))
        assert scores[2] == pytest.approx(metrics.log_loss(truth, proba))
    # a class missing from the test rows
    keep = truth > 0
    part = tuple(values[keep] for values in output)
    scores, _ = calc_metric(part, names, classes)
    assert np.isnan(scores[:2]).all() and np.isfinite(scores[2:]).all()


def test_shuffled_labels_follow_groups():
    groups = np.repeat(np.arange(20), 3)
    y = (np.arange(20) % 2)[groups]
    shuffled = _shuffle_labels(y, groups, 0)
    assert not np.array_equal(shuffled, y)
    assert all(len(set(shuffled[groups == g])) == 1 for g in range(20))
    mixed = np.arange(60) % 2
    with pytest.warns(UserWarning, match="Labels differ within groups"):
        assert _shuffle_labels(mixed, groups, 0).sum() == 30


def test_permutation_test_on_complete_runs():
    clf = ("sklearn.naive_bayes", "GaussianNB", {})
    options = dict(n_splits=5, test_size=0.25)
    X, y = table(effect=1.2)
    groups = list(range(len(y)))

    def runs(count):
        return [
            permuted_mean_score(X, y, groups, i, ["roc_auc_score"], clf, options, {})[0]
            for i in range(count)
        ]

    null = runs(39)
    assert null[:2] == runs(2)
    assert np.mean(null) == pytest.approx(0.5, abs=0.05)
    splits, indices, ratio = gen_splits(X=X, Y=y, groups=groups, **options)
    data = [
        calc_metric(
            train_test_kernel(X, y, splits, i, clf, False)[0], ["roc_auc_score"]
        )
        for i in indices
    ]
    df = scores_frame({"A": [scores[0] for scores, _ in data]})
    _, pvalues, adjusted = compute_pairwise_stats(df, ratio, permuted_means={"A": null})
    assert pvalues[0, 0] == adjusted[0, 0] == 1 / 40


def test_shap_summary_weighting(tmp_path):
    y_true, y_pred = np.array([1, 1, 0, 0]), np.array([1, 0, 0, 1])
    shaps = np.arange(8.0).reshape(4, 2)
    output = SimpleNamespace(
        feature_names=["a", "b"], output=[(y_true, y_pred, None)] * 2, shaps=[shaps] * 2
    )
    params = {"ml_wf.clf_info": FOREST, "ml_wf.permute": False}
    for weighted, factor in ((True, 0.5), (False, 1.0)):
        out = tmp_path / str(weighted)
        out.mkdir()
        gen_report_shap_class(
            [(params, SimpleNamespace(output=output))], f"{out}/", 1.0, weighted
        )
        (path,) = glob.glob(f"{out}/shap-*/summary_values*all_predictions.csv")
        saved = pd.read_csv(path, index_col=0)["split_0"]
        assert saved["b"] == pytest.approx(factor * shaps[:, 1].mean())


def test_tuning_scoring():
    X, y = table()
    split = [(np.arange(60), np.arange(60, 80))]
    grid = [["sklearn.neighbors", "KNeighborsClassifier", {}, {"n_neighbors": [1, 5]}]]
    args = (X, y, split, 0, grid, False)
    with pytest.raises(ValueError, match="not_a_metric"):
        train_test_kernel(*args, revised_statistics=True, tuning_scoring="not_a_metric")
    train_test_kernel(*args, revised_statistics=True, tuning_scoring="roc_auc")
    with pytest.raises(ValueError, match="revised_statistics"):
        gen_workflow({"tuning_scoring": "roc_auc", "revised_statistics": False})


def test_importance_caches_follow_the_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, _ = table()
    data = pd.DataFrame(X, columns=list("abcd"))
    data["y1"], data["y2"] = (X[:, 1] > 0).astype(int), (X[:, 2] > 0).astype(int)
    data.to_csv("table.csv", index=False)
    for target, feature in (("y1", 1), ("y2", 2)):
        inputs = {
            "filename": "table.csv",
            "x_indices": list("abcd"),
            "target_vars": [target],
            "n_splits": 1,
            "test_size": 0.25,
            "clf_info": [FOREST],
            "permute": [False],
            "gen_feature_importance": True,
            "gen_permutation_importance": True,
            "gen_shap": True,
            "nsamples": 14,
            "l1_reg": False,
            "metrics": ["accuracy_score"],
        }
        spec = gen_workflow(inputs, cache_dir=tmp_path / "cache")
        found = run_workflow(spec, "debug", {}).outputs
        assert np.argmax(found.feature_importance[0][0]) == feature
        assert np.argmax(found.permutation_importance[0][0]) == feature
        assert np.abs(found.shaps[0][0]).mean(axis=0).argmax() == feature


def test_revised_workflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, y = table()
    data = pd.DataFrame(X, columns=list("abcd")).assign(
        target=y, person=np.arange(len(y)) // 4 * 2 + y.ravel()
    )
    data.to_csv("table.csv", index=False)
    inputs = {
        "filename": str(tmp_path / "table.csv"),
        "x_indices": list("abcd"),
        "target_vars": ["target"],
        "group_var": "person",
        "n_splits": 4,
        "test_size": 0.25,
        "clf_info": [("sklearn.svm", "SVC", {}), oversampled_neighbors()],
        "permute": [True, False],
        "gen_shap": False,
        "metrics": ["roc_auc_score"],
        "revised_statistics": True,
        "tuning_scoring": "roc_auc",
        "stratify": True,
        "n_permutations": 3,
    }
    run_workflow(gen_workflow(inputs, cache_dir=tmp_path / "cache"), "debug", {})
    (path,) = glob.glob("out-*/stats-roc_auc_score-*.pkl")
    with open(path, "rb") as fp:
        saved = pickle.load(fp)
    assert {len(means) for means in saved["permuted_means"].values()} == {3}
    assert set(np.diag(saved["pvalues"])) <= {0.25, 0.5, 0.75, 1.0}
    assert glob.glob("out-*/performance_table-*/*corrected-ci*.csv")
