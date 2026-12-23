import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from ..classifier import gen_workflow, run_workflow
from ..tasks import (
    build_pipeline,
    create_model,
    gen_splits,
    get_permutation_importance,
    get_shap,
    read_file,
    train_test_kernel,
)

DATA = os.path.join(os.path.dirname(__file__), "data")
MIXED = os.path.join(DATA, "mixed_table.csv")
FEATURES = ["site", "age", "sex", "bmi", "stage", "lab"]
CATEGORICAL = ["site", "sex", "stage"]
LOGISTIC = ["sklearn.linear_model", "LogisticRegression", {}]


def read_mixed(categorical_vars=CATEGORICAL, x_indices=FEATURES):
    return read_file(
        MIXED, x_indices, ["outcome"], "subject", categorical_vars=categorical_vars
    )


def base_spec(**changes):
    spec = {
        "filename": MIXED,
        "x_indices": FEATURES,
        "categorical_vars": CATEGORICAL,
        "target_vars": ["outcome"],
        "group_var": "subject",
        "n_splits": 2,
        "n_permutations": 0,
        "test_size": 0.2,
        "clf_info": [LOGISTIC],
        "permute": [False],
        "metrics": ["roc_auc_score"],
    }
    return {**spec, **changes}


def test_read_file_types():
    X, _, _, names = read_mixed()
    assert names == FEATURES
    assert [c for c in X if X[c].dtype == "category"] == CATEGORICAL
    # number codes become labels, without a ".0" from the missing values
    assert list(X["stage"].cat.categories) == ["1", "2", "3", "4"]
    raw = pd.read_csv(MIXED)
    assert (X.isna() == raw[FEATURES].isna()).all(axis=None)


def test_read_file_positions_and_auto():
    by_name, *_ = read_mixed()
    by_position, *_ = read_mixed([1, 3, 5], [1, 2, 3, 4, 5, 6])
    pd.testing.assert_frame_equal(by_name, by_position)
    auto, *_ = read_mixed("auto")
    assert [c for c in auto if auto[c].dtype == "category"] == ["site", "sex"]


def test_read_file_rejects_bad_declarations():
    with pytest.raises(ValueError, match="sex.*not numeric"):
        read_mixed(["site"])
    with pytest.raises(ValueError, match="not among"):
        read_mixed(["site", "sex", "outcome"])
    with pytest.raises(ValueError, match="auto"):
        read_mixed("site")


def test_numeric_specs_still_get_an_array():
    X, *_ = read_file(MIXED, ["age", "lab"], ["outcome"])
    assert isinstance(X, np.ndarray)


@pytest.mark.parametrize("column", ["site", "sex", "stage"])
def test_category_only_in_test_rows(column):
    X, Y, _, _ = read_mixed()
    X[column] = X[column].cat.add_categories("unseen")
    test = np.arange(40)
    X.loc[X.index[test], column] = "unseen"
    split = [(np.arange(40, len(X)), test)]
    (_, _, proba), (pipe, _, _) = train_test_kernel(X, Y, split, 0, LOGISTIC, False)
    assert np.isfinite(proba).all()
    encoded = pipe[:1].transform(X.iloc[test])
    levels = [c for c in encoded if str(c).startswith(f"{column}_")]
    assert len(levels) >= 2  # an unseen level is distinct from every known one
    assert (encoded[levels] == 0).all(axis=None)


def test_preprocessing_uses_training_rows_only():
    X, Y, _, _ = read_mixed()
    train, test = np.arange(200), np.arange(200, 300)
    changed = X.copy()
    changed.loc[changed.index[test], ["age", "bmi", "lab"]] = 1e6
    fits = [
        train_test_kernel(x, Y, [(train, test)], 0, LOGISTIC, False)[1][0]
        for x in (X, changed)
    ]
    np.testing.assert_array_equal(fits[0][-1].coef_, fits[1][-1].coef_)


def test_importance_is_per_original_column():
    X, Y, groups, _ = read_mixed()
    splits, _, _ = gen_splits(1, 0.2, X, Y, groups)
    (_, _, proba), model = train_test_kernel(X, Y, splits, 0, LOGISTIC, False)
    importance = get_permutation_importance(X, Y, False, model)
    assert importance.shape == (len(FEATURES),)
    shaps = get_shap(X, False, model, gen_shap=True, nsamples=62, l1_reg=False)
    assert shaps.shape == (len(splits[0][1]), len(FEATURES))
    # SHAP values add up to the prediction, up to one constant (the base value)
    residual = proba[:, 1] - shaps.sum(axis=1)
    assert np.ptp(residual) < 1e-6


def test_example_spec_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = {**example("classification_mixed_spec.json"), "filename": MIXED}
    spec["n_splits"] = 2
    X, Y, groups, _ = read_mixed()
    train, test = gen_splits(2, 0.2, X, Y, groups)[0][0]
    assert X.isna().any().sum() == 5
    # one site occurs only in the test rows of the first split
    assert "island" in set(X["site"].iloc[test]) - set(X["site"].iloc[train])
    result = run_workflow(gen_workflow(spec, cache_dir=tmp_path / "c"), "debug", {})
    for model in result.outputs.model:
        assert model.predict(read_mixed()[0]).shape == (300,)
    assert np.isfinite(np.array(result.outputs.score, dtype=float)).all()


def example(name):
    path = os.path.join(os.path.dirname(__file__), "..", "..", "examples", name)
    if not os.path.exists(path):
        pytest.skip("examples are not part of the installed package")
    with open(path) as fp:
        return json.load(fp)


def test_text_first_column_keeps_other_columns():
    # An array whose first column is text used to be cut down to that column.
    X = np.array([["a", 1.0], ["b", 2.0], ["a", 3.0], ["b", 4.0]] * 5, dtype=object)
    y = np.array([0, 1] * 10)
    steps = [["sklearn.preprocessing", "OneHotEncoder"], LOGISTIC]
    split = [(np.arange(16), np.arange(16, 20))]
    _, (pipe, _, _) = train_test_kernel(X, y, split, 0, steps, False)
    assert pipe.n_features_in_ == 2


def test_single_text_column():
    X = np.array([["good day"], ["bad day"]] * 10, dtype=object)
    y = np.array([0, 1] * 10)
    steps = [["sklearn.feature_extraction.text", "CountVectorizer"], LOGISTIC]
    split = [(np.arange(16), np.arange(16, 20))]
    (_, predicted, _), _ = train_test_kernel(X, y, split, 0, steps, False)
    np.testing.assert_array_equal(predicted, y[16:])
    create_model(X, y, steps, False)


def test_removed_sklearn_settings_are_translated():
    module = "sklearn.linear_model"
    params = {"penalty": "l1", "solver": "liblinear"}
    assert build_pipeline([module, "LogisticRegression", params])[-1].l1_ratio == 1
    assert build_pipeline([module, "LogisticRegressionCV", params])[-1].l1_ratios == [1]
    none = build_pipeline([module, "LogisticRegression", {"penalty": None}])[-1]
    assert none.C == np.inf
    with pytest.warns(UserWarning, match="normalize"):
        build_pipeline([module, "LassoCV", {"normalize": True}])
    with pytest.raises(TypeError, match="normalize"):
        build_pipeline([[module, "LassoCV", {"normalize": True}]])


def test_cache_follows_target_and_file_contents(tmp_path, monkeypatch):
    # SHAP results were reused for another target, because models were
    # identified by their settings alone, and an edited CSV was not read again.
    monkeypatch.chdir(tmp_path)
    rng = np.random.RandomState(0)
    X = rng.randn(80, 3)
    df = pd.DataFrame(X, columns=list("abc"))
    df["y1"], df["y2"] = (X[:, 0] > 0).astype(int), (X[:, 1] > 0).astype(int)
    df.to_csv("d.csv", index=False)

    def top_feature(target):
        spec = base_spec(
            filename="d.csv",
            x_indices=[0, 1, 2],
            categorical_vars=None,
            group_var=None,
            target_vars=[target],
            gen_shap=True,
            nsamples=6,
            l1_reg=False,
        )
        out = run_workflow(gen_workflow(spec, tmp_path / "cache"), "debug", {}).outputs
        return np.abs(out.shaps[0][0]).mean(axis=0).argmax()

    assert top_feature("y1") == 0
    assert top_feature("y2") == 1
    df["y1"] = (X[:, 2] > 0).astype(int)
    df.to_csv("d.csv", index=False)
    assert top_feature("y1") == 2


def test_failed_model_reports_its_error(tmp_path):
    # With parallel workers this used to wait forever or raise an unrelated
    # error. Run in a subprocess so that a hang fails the test.
    spec = base_spec(clf_info=[["sklearn.svm", "SVC", {"kernel": "wrong"}]])
    (tmp_path / "s.json").write_text(json.dumps(spec))
    cmd = [sys.executable, "-c", "from pydra_ml.cli import main; main()"]
    run = subprocess.run(
        cmd + ["-s", "s.json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert run.returncode != 0
    assert "kernel" in run.stderr
