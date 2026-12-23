import json
import os
import pickle
import subprocess
import sys
import typing as ty

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from pydra.compose import python
from pydra.utils.hash import hash_function
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pydra_ml.tasks import _fit_pipeline, build_pipeline

N_SAMPLES, N_FEATURES = 120, 3

STEPS = {
    "logistic": lambda: [("clf", LogisticRegression())],
    "random_forest": lambda: [
        ("clf", RandomForestClassifier(n_estimators=3, random_state=0))
    ],
    "gradient_boosting": lambda: [
        ("clf", GradientBoostingClassifier(n_estimators=3, random_state=0))
    ],
    "hist_gradient_boosting": lambda: [
        ("clf", HistGradientBoostingClassifier(max_iter=3, random_state=0))
    ],
    "mlp": lambda: [
        ("std", StandardScaler()),
        ("clf", MLPClassifier(max_iter=5, random_state=0)),
    ],
    "svc": lambda: [("std", StandardScaler()), ("clf", SVC())],
    "smote": lambda: [("smote", SMOTE(random_state=0)), ("clf", LogisticRegression())],
}
CLF_INFO = {
    "logistic": ("sklearn.linear_model", "LogisticRegression"),
    "random_forest": (
        "sklearn.ensemble",
        "RandomForestClassifier",
        {"n_estimators": 3},
    ),
    "gradient_boosting": (
        "sklearn.ensemble",
        "GradientBoostingClassifier",
        {"n_estimators": 3},
    ),
    "hist_gradient_boosting": (
        "sklearn.ensemble",
        "HistGradientBoostingClassifier",
        {"max_iter": 3},
    ),
    "mlp": ("sklearn.neural_network", "MLPClassifier", {"max_iter": 5}),
    "svc": ("sklearn.svm", "SVC"),
}
PIPELINES = {"sklearn": SkPipeline, "imblearn": ImbPipeline, "stamped": None}
CASES = [
    (p, s)
    for p in PIPELINES
    for s in STEPS
    if (p, s) != ("sklearn", "smote") and (p != "stamped" or s in CLF_INFO)
]


def _data():
    return np.random.RandomState(0).randn(N_SAMPLES, N_FEATURES)


def make(pipeline, steps):
    if pipeline == "stamped":
        return build_pipeline(CLF_INFO[steps])
    return PIPELINES[pipeline](STEPS[steps]())


def fit(pipeline, steps, column):
    X = _data()
    if pipeline == "stamped":
        return _fit_pipeline(CLF_INFO[steps], X, X[:, column] > 0, seed=0)
    return make(pipeline, steps).fit(X, X[:, column] > 0)


@python.define
def Coefs(model: ty.Any) -> list:
    return model[-1].coef_.round(2).ravel().tolist()


@pytest.mark.parametrize("pipeline", PIPELINES)
def test_cached_task_sees_each_fit(pipeline, tmp_path):
    for column in range(N_FEATURES):
        model = fit(pipeline, "logistic", column)
        expected = model[-1].coef_.round(2).ravel().tolist()
        assert Coefs(model=model)(cache_root=tmp_path).out == expected


@pytest.mark.parametrize("pipeline,steps", CASES)
def test_different_data_hash_differently(pipeline, steps):
    assert hash_function(fit(pipeline, steps, 0)) != hash_function(
        fit(pipeline, steps, 1)
    )


@pytest.mark.parametrize("pipeline,steps", CASES)
def test_fitting_changes_hash(pipeline, steps):
    assert hash_function(make(pipeline, steps)) != hash_function(
        fit(pipeline, steps, 0)
    )


@pytest.mark.parametrize("pipeline,steps", CASES)
def test_identical_fits_hash_equal(pipeline, steps):
    assert hash_function(fit(pipeline, steps, 0)) == hash_function(
        fit(pipeline, steps, 0)
    )


@pytest.mark.parametrize("pipeline,steps", CASES)
def test_hash_survives_pickle(pipeline, steps):
    model = fit(pipeline, steps, 0)
    assert hash_function(pickle.loads(pickle.dumps(model))) == hash_function(model)


def test_identical_fits_hash_equal_across_processes():
    script = (
        "import json\n"
        "from pydra.utils.hash import hash_function\n"
        "from pydra_ml.tests.test_hash import CASES, fit\n"
        "print(json.dumps([hash_function(fit(p, s, 0)) for p, s in CASES]))\n"
    )
    hashes = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=600,
        )
        hashes.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert hashes[0] == hashes[1]
    assert hashes[0] == [hash_function(fit(p, s, 0)) for p, s in CASES]


@pytest.mark.parametrize("pipeline", ["sklearn", "imblearn"])
def test_hash_ignores_array_memory_layout(pipeline):
    X = np.random.RandomState(0).randn(N_SAMPLES, N_FEATURES)
    view, copy = X[:, 0], np.ascontiguousarray(X[:, 0])
    models = [
        PIPELINES[pipeline]([("knn", KNeighborsRegressor())]).fit(X, y)
        for y in (view, copy)
    ]
    assert hash_function(models[0]) == hash_function(models[1])
    assert hash_function(pickle.loads(pickle.dumps(models[0]))) == hash_function(
        models[0]
    )


def test_hash_distinguishes_array_dtype():
    X = np.random.RandomState(0).randn(N_SAMPLES, N_FEATURES)
    y = X[:, 0] > 0
    models = [
        SkPipeline([("clf", LogisticRegression())]).fit(X, y.astype(dtype))
        for dtype in (bool, np.int8)
    ]
    assert hash_function(models[0]) != hash_function(models[1])


def test_refit_replaces_stamp():
    X = _data()
    model = fit("stamped", "logistic", 0)
    model.fit(X, X[:, 1] > 0)
    assert hash_function(model) == hash_function(fit("stamped", "logistic", 1))


def test_set_params_after_fit_changes_hash():
    model = fit("stamped", "logistic", 0)
    before = hash_function(model)
    model.set_params(LogisticRegression__tol=0.5)
    assert hash_function(model) != before


def _rewrite(csv, text, edit):
    """Write ``text`` to ``csv`` as the ``edit``-th in-place edit, each 1 s after the last."""
    csv.write_text(text)
    stat = csv.stat()
    # 1 s steps are coarser than any filesystem's mtime resolution
    os.utime(csv, ns=(stat.st_atime_ns, stat.st_mtime_ns + edit * 10**9))


def test_workflow_sees_csv_edited_in_place(tmp_path, monkeypatch):
    from pydra_ml.classifier import gen_workflow, run_workflow

    monkeypatch.chdir(tmp_path)
    source = os.path.join(os.path.dirname(__file__), "data", "breast_cancer.csv")
    with open(source) as f:
        header, body = f.read().split("\n", 1)
    csv, cache, names = tmp_path / "data.csv", tmp_path / "cache", []
    for edit, prefix in enumerate(("first", "second")):
        columns = [c if c == "target" else f"{prefix}_{c}" for c in header.split(",")]
        _rewrite(csv, ",".join(columns) + "\n" + body, edit)
        inputs = {
            "filename": str(csv),
            "x_indices": [0, 1],
            "target_vars": ("target",),
            "group_var": None,
            "n_splits": 2,
            "test_size": 0.2,
            "clf_info": [("sklearn.linear_model", "LogisticRegression")],
            "permute": [False],
            "gen_feature_importance": False,
            "gen_permutation_importance": False,
            "permutation_importance_n_repeats": 5,
            "permutation_importance_scoring": "accuracy",
            "gen_shap": False,
            "nsamples": 15,
            "l1_reg": "aic",
            "plot_top_n_shap": 16,
            "metrics": ["accuracy_score"],
        }
        result = run_workflow(gen_workflow(inputs, cache_dir=cache), "debug", {})
        names.append(result.outputs.feature_names[0])
    assert [n[0].split("_")[0] for n in names] == ["first", "second"]


def test_fitting_computes_no_digest(monkeypatch):
    from sklearn.model_selection import GridSearchCV

    import pydra_ml.tasks as tasks

    calls = []
    digest = tasks._fit_digest
    monkeypatch.setattr(tasks, "_fit_digest", lambda e: calls.append(e) or digest(e))
    X = _data()
    pipe = build_pipeline(CLF_INFO["logistic"])
    GridSearchCV(pipe, {"LogisticRegression__tol": [1e-4, 1e-3]}, cv=2).fit(
        X, X[:, 0] > 0
    )
    assert calls == []
