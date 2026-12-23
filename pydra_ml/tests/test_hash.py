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

import pydra_ml.tasks  # noqa: F401  registers the estimator serializer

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
PIPELINES = {"sklearn": SkPipeline, "imblearn": ImbPipeline}
CASES = [(p, s) for p in PIPELINES for s in STEPS if (p, s) != ("sklearn", "smote")]


def make(pipeline, steps):
    return PIPELINES[pipeline](STEPS[steps]())


def fit(pipeline, steps, column):
    X = np.random.RandomState(0).randn(N_SAMPLES, N_FEATURES)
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


@pytest.mark.parametrize("pipeline", PIPELINES)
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
