#!/usr/bin/env python

import io
import pickle
import typing as ty

import numpy as np
from imblearn.pipeline import Pipeline
from pydra.utils.hash import Cache, register_serializer
from sklearn.base import BaseEstimator

PICKLE_PROTOCOL = 5  # pinned so the hash does not follow the interpreter's default


class _ContentPickler(pickle.Pickler):
    """Pickler whose bytes depend only on content, not object identity or memory layout."""

    def __init__(self, file):
        super().__init__(file, protocol=PICKLE_PROTOCOL)
        self.fast = True  # no memo: shared and distinct equal objects pickle alike

    def reducer_override(self, obj):
        if type(obj) is not np.ndarray:
            return NotImplemented
        if obj.dtype.hasobject:
            values = obj.ravel().tolist()
        else:
            values = np.ascontiguousarray(obj).tobytes()
        return np.ndarray, (obj.dtype, obj.shape, values)


@register_serializer
def bytes_repr_estimator(obj: BaseEstimator, cache: Cache):
    """Hash an estimator by its content pickle: class, parameters and fitted state."""
    buffer = io.BytesIO()
    _ContentPickler(buffer).dump(obj)
    yield buffer.getvalue()


def read_file(filename, x_indices=None, target_vars=None, group=None):
    """Read a CSV data file

    :param filename: CSV filename containing a column header
    :param x_indices: integer or string indices
    :param target_vars: Target variables to use
    :param group: CSV column name containing grouping information
    :return: Tuple containing train data, target data, groups, features
    """
    import pandas as pd

    data = pd.read_csv(filename)
    if isinstance(x_indices[0], int):
        X = data.iloc[:, x_indices]
    elif isinstance(x_indices[0], str):
        X = data[x_indices]
    else:
        raise ValueError(f"{x_indices} is not a list of string or ints")
    Y = data[list(target_vars)]
    if group is None:
        groups = list(range(X.shape[0]))
    else:
        groups = data[group].values
    feature_names = list(X.columns)
    return X.values, Y.values, groups, feature_names


def gen_splits(n_splits, test_size, X, Y, groups=None, random_state=0):
    """Generate train-test splits for the data.

    Uses GroupShuffleSplit from scikit-learn

    :param n_splits: Number of splits
    :param test_size: fractional test size
    :param X: Sample feature data
    :param Y: Sample target data
    :param groups: Grouping of sample data for shufflesplit
    :param random_state: randomization for shuffling (default 0)
    :return: splits, indices to splits, and the realized mean test/train
        sample-count ratio across those splits (used by report.py's
        between-model significance test; computed from the actual split
        arrays rather than from `test_size` directly since GroupShuffleSplit
        selects whole groups, so the realized sample-level ratio can differ
        from the nominal fraction when group sizes are uneven)
    """
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(
        n_splits=n_splits, test_size=test_size, random_state=random_state
    )
    train_test_splits = list(gss.split(X, Y, groups=groups))
    split_indices = list(range(n_splits))
    test_train_ratio = sum(
        len(test) / len(train) for train, test in train_test_splits
    ) / len(train_test_splits)
    return train_test_splits, split_indices, test_train_ratio


def _target_sample_weights(y, n_bins=10):
    """Inverse-frequency sample weights for a skewed/imbalanced target.

    A classification target (at most `n_bins` unique values) is weighted by
    exact inverse class frequency. A continuous regression target is binned
    into `n_bins` equal-width bins first, then weighted by inverse bin
    frequency, the regression analogue of class rebalancing (rare target
    ranges get upweighted same as rare classes). Weights are normalized to
    a mean of 1 so they don't change the overall loss scale.

    :param y: Target values for the samples being fit
    :param n_bins: Number of bins to discretize a continuous target into
    :return: Per-sample weights, same length as y
    """
    import numpy as np

    y = np.asarray(y, dtype=float)
    uniques, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    if uniques.size > n_bins:
        bin_counts, edges = np.histogram(y, bins=n_bins)
        inverse = np.clip(np.digitize(y, edges[1:-1]), 0, n_bins - 1)
        counts = bin_counts
    weights = 1.0 / counts[inverse]
    return weights * (len(weights) / weights.sum())


def _fit_with_optional_target_weights(pipe, X, y, balance_target, target_n_bins):
    """Fit pipe, optionally weighting samples by inverse target frequency.

    Falls back to an unweighted fit (with a warning) if the final estimator
    doesn't accept sample_weight.
    """
    if not balance_target:
        pipe.fit(X, y)
        return
    weights = _target_sample_weights(y, n_bins=target_n_bins)
    final_step_name = pipe.steps[-1][0]
    try:
        pipe.fit(X, y, **{f"{final_step_name}__sample_weight": weights})
    except TypeError as e:
        import warnings

        warnings.warn(
            f"balance_target is set, but {pipe.steps[-1][1]} does not accept "
            f"sample_weight, so it will be fit unweighted instead.\n\t{e}\n"
        )
        pipe.fit(X, y)


def train_test_kernel(
    X,
    y,
    train_test_split,
    split_index,
    clf_info,
    permute,
    balance_target=False,
    target_n_bins=10,
):
    """Core model fitting and predicting function

    :param X: Input features
    :param y: Target variables
    :param train_test_split: split indices
    :param split_index: which index to use
    :param clf_info: how to construct the classifier
    :param permute: whether to run it in permuted mode or not
    :param balance_target: whether to fit with inverse target-frequency
        sample weights, to counter a skewed/imbalanced target
    :param target_n_bins: number of bins to discretize a continuous target
        into when computing balance_target weights
    :return: outputs, trained classifier with sample indices
    """
    import numpy as np
    from imblearn.pipeline import Pipeline

    def to_instance(clf_info):
        mod = __import__(clf_info[0], fromlist=[clf_info[1]])
        params = {}
        if len(clf_info) > 2:
            params = clf_info[2]
        clf = getattr(mod, clf_info[1])(**params)
        if len(clf_info) == 4:
            from sklearn.model_selection import GridSearchCV

            clf = GridSearchCV(clf, param_grid=clf_info[3])
        return clf

    if isinstance(clf_info[0], list):
        # Process as a pipeline constructor
        steps = []
        for val in clf_info:
            step = to_instance(val)
            steps.append((val[1], step))
        pipe = Pipeline(steps)
    else:
        clf = to_instance(clf_info)
        from sklearn.preprocessing import StandardScaler

        pipe = Pipeline([("std", StandardScaler()), (clf_info[1], clf)])

    train_index, test_index = train_test_split[split_index]
    y = y.ravel()
    if type(X[0][0]) is str:
        # it's loaded as bytes, so we need to decode as utf-8
        X = np.array([str.encode(n[0]).decode("utf-8") for n in X])
    if permute:
        # Seeded by split_index so the permuted-label null model is
        # reproducible across runs (and so pydra's result caching, which
        # hashes task inputs, actually reflects what was computed).
        y_train = y[np.random.RandomState(split_index).permutation(train_index)]
    else:
        y_train = y[train_index]
    _fit_with_optional_target_weights(
        pipe, X[train_index], y_train, balance_target, target_n_bins
    )
    predicted = pipe.predict(X[test_index])
    try:
        predicted_proba = pipe.predict_proba(X[test_index])
    except AttributeError:
        predicted_proba = None
    return (y[test_index], predicted, predicted_proba), (pipe, train_index, test_index)


# sklearn.metrics functions that score predicted probabilities of the
# positive class, not hard predicted labels. Passing hard 0/1 predictions
# to these silently gives a badly wrong score (e.g. log_loss can be off by
# an order of magnitude) rather than raising.
_PROBABILITY_METRICS = {
    "roc_auc_score",
    "average_precision_score",
    "log_loss",
    "brier_score_loss",
    "top_k_accuracy_score",
}


def calc_metric(output, metrics):
    """Calculate the scores for the predicted outputs

    :param output: true, predicted output
    :param metrics: list of metrics to evaluate
    :return: list of scores and pass the output
    """
    score = []
    for metric in metrics:
        metric_mod = __import__("sklearn.metrics", fromlist=[metric])
        metric_func = getattr(metric_mod, metric)
        if metric in _PROBABILITY_METRICS:
            if output[2] is not None:
                # Pass the predicted probability of the positive class.
                score.append(metric_func(output[0], output[2][:, 1]))
                continue
            import warnings

            warnings.warn(
                f"{metric} expects predicted probabilities, but this "
                "pipeline's final estimator does not implement "
                "predict_proba; falling back to hard predicted labels, "
                "which can badly misrepresent this metric."
            )
        score.append(metric_func(output[0], output[1]))
    return score, output


def get_feature_importance(
    *,
    permute: bool,
    model: ty.Tuple[Pipeline, list, list],
    gen_feature_importance: bool = True,
):
    """Compute feature importance for the model

    Parameters
    ----------
    permute : bool
        Whether or not to run the model in permuted mode
    model : tuple(imblearn.pipeline.Pipeline, list, list)
        The model to compute feature importance for
    gen_feature_importance : bool
        Whether or not to generate the feature importance
    Returns
    -------
    list
        List of feature importance
    """
    if permute or not gen_feature_importance:
        return []
    pipeline, train_index, test_index = model
    pipeline_steps = pipeline.steps[-1][1]
    model_name = str(pipeline_steps)
    # Each model type may have a different method or none at all.
    # See here for sklearn models: https://scikit-learn.org/stable/supervised_learning.html
    tree_models = [
        "Tree",
        "Forest",
        "Boost",
        "XGB",
    ]  # not available for Bagging methods, voting methods or  'xgboost' library models.
    if any(n in model_name for n in tree_models):
        # Tree model is in model_name
        feature_importance = (
            pipeline_steps.feature_importances_
        )  # for decision tree, Random Forest, or boosting algorithms
    elif "MLP" in model_name:
        feature_importance = (
            pipeline_steps.coefs_
        )  # for multi-layer perceptron, which returns a list
    # elif 'LinearRegression' in model_name:
    # 	feature_importance = pipeline.coef_  # for LinearRegression in particular
    else:
        try:
            feature_importance = pipeline_steps.coef_  # for linear models
        except AttributeError as e:
            import warnings

            warnings.warn(f""""

                Warning: you set gen_feature_importance to true, but it
                could not be computed and will be returned as an empty list
                because after running this

                pipeline_steps = pipeline.steps[-1][1]

                none of the following methods worked:

                pipeline_steps.feature_importances_
                pipeline_steps.coefs_
                pipeline_steps.coef_

                Please add correct method in tasks.py or if non-existent,
                set gen_feature_importance to false in the spec file.

                This is the error that was returned by sklearn:\n\t{e}\n
                """)
            feature_importance = []
    return feature_importance


def get_permutation_importance(
    X,
    y,
    permute,
    model,
    permutation_importance_n_repeats=5,
    permutation_importance_scoring=None,
    gen_permutation_importance=True,
):
    if permute or not gen_permutation_importance:
        return []
    from sklearn.inspection import permutation_importance

    pipe, train_index, test_index = model
    results = permutation_importance(
        pipe,
        X[test_index],
        y[test_index].ravel(),
        scoring=permutation_importance_scoring,
        n_repeats=permutation_importance_n_repeats,
    )
    permutation_feature_importance = results.importances_mean
    return permutation_feature_importance


def get_shap(X, permute, model, gen_shap=False, nsamples="auto", l1_reg="aic"):
    """Compute shap information for the test data

    :param X: sample data
    :param permute: whether model was permuted or not
    :param model: model containing trained classifier and train/test index
    :param gen_shap: whether to generate shap features
    :param nsamples: number of samples for shap evaluation
    :param l1_reg: L1 regularization for shap evaluation
    :return: shap values for each test sample
    """
    if permute or not gen_shap:
        return []
    pipe, train_index, test_index = model
    import shap

    if hasattr(pipe, "predict_proba"):
        # Explain the predicted probability of the positive class rather
        # than the hard predicted label: KernelSHAP on a step function
        # (hard 0/1 predictions) gives noisier, less informative
        # attributions than on the underlying continuous score.
        def predict_fn(x):
            return pipe.predict_proba(x)[:, 1]

    else:
        predict_fn = pipe.predict

    explainer = shap.KernelExplainer(predict_fn, shap.kmeans(X[train_index], 5))
    shaps = explainer.shap_values(
        X[test_index], nsamples=nsamples, l1_reg=l1_reg, silent=True
    )
    return shaps


def create_model(X, y, clf_info, permute, balance_target=False, target_n_bins=10):
    """Train a model with all the data

    :param X: Input features
    :param y: Target variables
    :param clf_info: how to construct the classifier
    :param permute: whether to run it in permuted mode or not
    :param balance_target: whether to fit with inverse target-frequency
        sample weights, to counter a skewed/imbalanced target
    :param target_n_bins: number of bins to discretize a continuous target
        into when computing balance_target weights
    :return: training error, classifier
    """
    import numpy as np
    from imblearn.pipeline import Pipeline

    def to_instance(clf_info):
        mod = __import__(clf_info[0], fromlist=[clf_info[1]])
        params = {}
        if len(clf_info) > 2:
            params = clf_info[2]
        clf = getattr(mod, clf_info[1])(**params)
        if len(clf_info) == 4:
            from sklearn.model_selection import GridSearchCV

            clf = GridSearchCV(clf, param_grid=clf_info[3])
        return clf

    if isinstance(clf_info[0], list):
        # Process as a pipeline constructor
        steps = []
        for val in clf_info:
            step = to_instance(val)
            steps.append((val[1], step))
        pipe = Pipeline(steps)
    else:
        clf = to_instance(clf_info)
        from sklearn.preprocessing import StandardScaler

        pipe = Pipeline([("std", StandardScaler()), (clf_info[1], clf)])

    y = y.ravel()
    if permute:
        # Seeded for reproducibility, same rationale as train_test_kernel.
        y_fit = y[np.random.RandomState(0).permutation(len(y))]
    else:
        y_fit = y
    _fit_with_optional_target_weights(pipe, X, y_fit, balance_target, target_n_bins)
    predicted = pipe.predict(X)
    return (y, predicted), pipe
