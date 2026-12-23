#!/usr/bin/env python

import hashlib
import io
import typing as ty

import cloudpickle
import numpy as np
from imblearn.pipeline import Pipeline
from pydra.utils.hash import Cache, register_serializer
from sklearn.base import BaseEstimator
from sklearn.utils.metaestimators import available_if

PICKLE_PROTOCOL = 5  # pinned so the digest does not follow the interpreter's default


class Data:
    """Holds an array or data frame passed between pydra tasks.

    pydra compares task inputs with ``!=`` when it describes a failed task. A
    bare array or data frame answers that elementwise, which raises inside
    pydra's scheduler and leaves the run waiting forever. This holder compares
    by identity, prints as one line, and is hashed by its contents.
    """

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        shape = getattr(self.value, "shape", len(self.value))
        return f"<{type(self.value).__name__} {shape}>"

    def __bytes_repr__(self, cache: Cache):
        import joblib
        import pandas as pd

        yield b"pydra_ml.Data:"
        if isinstance(self.value, pd.DataFrame):
            for name, column in self.value.items():
                yield f"{name}|{column.dtype.name}|".encode()
                yield pd.util.hash_pandas_object(column, index=False).values.tobytes()
        else:
            yield joblib.hash(self.value).encode()


def unwrap(value):
    """Return the contents of a `Data` holder, or any other value unchanged."""
    return value.value if isinstance(value, Data) else value


class _ContentPickler(cloudpickle.Pickler):
    """Pickler whose bytes depend only on content, not object identity or memory layout."""

    def __init__(self, file):
        super().__init__(file, protocol=PICKLE_PROTOCOL)
        self.fast = True  # no memo: shared and distinct equal objects pickle alike

    def reducer_override(self, obj):
        if type(obj) is not np.ndarray:
            return super().reducer_override(obj)
        if obj.dtype.hasobject:
            values = obj.ravel().tolist()
        else:
            values = np.ascontiguousarray(obj).tobytes()
        return np.ndarray, (obj.dtype, obj.shape, values)


def _fit_digest(estimator):
    """Digest of an estimator's class, parameters and fitted state, without its stamp."""
    state = estimator.__getstate__()
    state = {k: v for k, v in state.items() if k != "fit_digest_"}
    buffer = io.BytesIO()
    _ContentPickler(buffer).dump((type(estimator), state))
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _mark_fit(pipe):
    """Record a digest of the fitted state, which identifies the model to pydra."""
    pipe.fit_digest_ = _fit_digest(pipe)
    return pipe


def _unstamping(name):
    """A ``Pipeline`` fit method that drops ``fit_digest_`` before fitting."""

    def method(self, *args, **params):
        self.__dict__.pop("fit_digest_", None)
        return getattr(super(StampedPipeline, self), name)(*args, **params)

    method.__name__ = name
    return available_if(lambda self: hasattr(super(StampedPipeline, self), name))(
        method
    )


class StampedPipeline(Pipeline):
    """imblearn Pipeline whose ``fit_digest_`` stamp is dropped by every fit and by
    ``set_params``; `_fit_pipeline` sets it once fitting is done."""

    fit = _unstamping("fit")
    fit_transform = _unstamping("fit_transform")
    fit_predict = _unstamping("fit_predict")
    fit_resample = _unstamping("fit_resample")

    def set_params(self, **params):
        self.__dict__.pop("fit_digest_", None)
        return super().set_params(**params)


@register_serializer
def bytes_repr_estimator(obj: BaseEstimator, cache: Cache):
    """Hash an estimator by its fit digest: the stamp if set, else computed."""
    digest = getattr(obj, "fit_digest_", None) or _fit_digest(obj)
    yield f"sklearn.base.BaseEstimator:{digest}".encode()


def _take(X, index):
    """Select rows by position from an array or a data frame."""
    return X.iloc[index] if hasattr(X, "iloc") else X[index]


def _model_input(X):
    """Turn a single text column into the 1-D input text vectorizers expect."""
    import numpy as np

    if not hasattr(X, "iloc") and X.shape[1] == 1 and type(X[0][0]) is str:
        return np.array([row[0] for row in X])
    return X


def _to_category(column):
    """Convert a column to text categories, keeping missing values missing."""
    import pandas as pd

    present = column.notna()
    values = column[present]
    if pd.api.types.is_float_dtype(values) and (values % 1 == 0).all():
        values = values.astype("int64")  # 1.0 and 1 name the same category
    labels = pd.Series(None, index=column.index, dtype=object)
    labels[present] = values.astype(str).astype(object)
    return pd.Categorical(labels, categories=sorted(set(labels[present])))


def _categorical_columns(data, X, categorical_vars):
    """Resolve the ``categorical_vars`` spec entry to column names of X."""
    from pandas.api.types import is_numeric_dtype

    non_numeric = [c for c in X.columns if not is_numeric_dtype(X[c])]
    if categorical_vars == "auto":
        return non_numeric
    if isinstance(categorical_vars, str):
        raise ValueError(
            'categorical_vars must be "auto" or a list of column names or '
            f"positions, not {categorical_vars!r}"
        )
    names = [data.columns[c] if isinstance(c, int) else c for c in categorical_vars]
    unknown = [c for c in names if c not in X.columns]
    if unknown:
        raise ValueError(f"categorical_vars not among the x_indices columns: {unknown}")
    undeclared = [c for c in non_numeric if c not in names]
    if undeclared:
        raise ValueError(
            f"columns {undeclared} are not numeric; add them to categorical_vars"
        )
    return names


def read_file(
    filename, x_indices=None, target_vars=None, group=None, categorical_vars=None
):
    """Read a CSV data file

    :param filename: CSV filename containing a column header
    :param x_indices: integer or string indices
    :param target_vars: Target variables to use
    :param group: CSV column name containing grouping information
    :param categorical_vars: names or 0-based positions of the feature columns
        that hold categories, or "auto" for every feature column that is not
        numeric. When given, the features are returned as a data frame with
        float and category columns instead of an array.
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
    if not categorical_vars:
        return X.values, Y.values, groups, feature_names
    categorical = _categorical_columns(data, X, categorical_vars)
    X = pd.DataFrame(
        {
            c: _to_category(X[c]) if c in categorical else X[c].astype(float)
            for c in X.columns
        }
    )
    return X, Y.values, groups, feature_names


def _update_params(module, name, params, single):
    """Translate settings that recent scikit-learn releases removed.

    :param single: whether the entry is a lone model, which `build_pipeline`
        always places after a StandardScaler
    :return: params accepted by current scikit-learn
    """
    import warnings

    if not module.startswith("sklearn.linear_model"):
        return params
    params = dict(params)
    if name.startswith("LogisticRegression") and "penalty" in params:
        penalty = params.pop("penalty")
        many = name.endswith("CV")
        if penalty in ("l1", "l2"):
            ratio = float(penalty == "l1")
            params["l1_ratios" if many else "l1_ratio"] = [ratio] if many else ratio
        elif penalty in (None, "none") and not many:
            params["C"] = float("inf")
        elif penalty != "elasticnet":
            raise ValueError(f"{name} cannot use penalty={penalty!r}")
    if "normalize" in params and (single or not params["normalize"]):
        if params.pop("normalize"):
            warnings.warn(
                f"{name}: scikit-learn removed the 'normalize' setting. It is "
                "ignored because the features are already standardized; a "
                "RidgeCV alpha grid now has a different scale."
            )
    return params


def _set_seeds(pipe, seed):
    """Seed every step whose random_state was left unset."""
    unset = {
        name: seed
        for name, value in pipe.get_params(deep=True).items()
        if name.split("__")[-1] == "random_state" and value is None
    }
    return pipe.set_params(**unset)


def _tune_pipeline(pipe):
    """Move each step's grid search out to a search over the whole pipeline.

    A search inside one step sees rows that earlier steps already resampled,
    scaled, or selected features from, using the rows it validates on. With
    oversampling, copies of one row land on both sides of its folds.

    :return: the pipeline without inner searches, and its grid (None if no step
        has one)
    """
    from itertools import product

    from sklearn.model_selection import GridSearchCV

    steps, grids = [], []
    for name, step in pipe.steps:
        if isinstance(step, GridSearchCV):
            grid = step.param_grid
            grid = [grid] if isinstance(grid, dict) else grid
            grids.append([{f"{name}__{k}": v for k, v in g.items()} for g in grid])
            step = step.estimator
        steps.append((name, step))
    if not grids:
        return pipe, None
    combined = [
        {k: v for g in parts for k, v in g.items()} for parts in product(*grids)
    ]
    return StampedPipeline(steps), combined


def _warn_if_tuning_resampled_rows(pipe):
    """Warn when a step's grid search only sees rows made by a sampler."""
    import warnings

    from sklearn.model_selection import GridSearchCV

    resampled = False
    for name, step in pipe.steps:
        if resampled and isinstance(step, GridSearchCV):
            warnings.warn(
                f"The grid search in {name} runs after a resampling step, so its "
                "folds can share copies of one row and it tends to pick settings "
                'that overfit. The spec option "revised_statistics": true tunes '
                "the whole pipeline instead."
            )
        resampled = resampled or hasattr(step, "fit_resample")


def _fit_pipeline(
    clf_info,
    X,
    y,
    seed,
    balance_target=False,
    target_n_bins=10,
    groups=None,
    revised_statistics=False,
    tuning_scoring=None,
):
    """Build, seed, and fit the pipeline for a ``clf_info`` entry."""
    pipe = build_pipeline(clf_info, categorical=hasattr(X, "iloc"))
    grid = None
    if revised_statistics:
        pipe, grid = _tune_pipeline(pipe)
    _set_seeds(pipe, seed)
    if grid is None:
        _warn_if_tuning_resampled_rows(pipe)
        _fit_with_optional_target_weights(pipe, X, y, balance_target, target_n_bins)
    else:
        from sklearn.base import is_classifier
        from sklearn.model_selection import (
            GridSearchCV,
            GroupKFold,
            StratifiedGroupKFold,
        )

        # rows of one group stay together, as in the outer splits
        groups = range(len(y)) if groups is None else groups
        splitter = StratifiedGroupKFold if is_classifier(pipe) else GroupKFold
        folds = splitter(min(5, len(set(groups))))
        # With a sampler, plain accuracy on the untouched validation rows would
        # reward ignoring the rare class that the sampler was added for.
        resamples = any(hasattr(step, "fit_resample") for _, step in pipe.steps)
        search = GridSearchCV(
            pipe,
            grid,
            cv=list(folds.split(X, y, groups)),
            scoring=tuning_scoring or ("balanced_accuracy" if resamples else None),
        )
        _fit_with_optional_target_weights(search, X, y, balance_target, target_n_bins)
        pipe = search.best_estimator_
    return _mark_fit(pipe)


def build_pipeline(clf_info, categorical=False):
    """Build the pipeline that a ``clf_info`` entry describes.

    A list of steps is used as written. A single model gets a StandardScaler in
    front and, for data with categorical columns, also skrub's TableVectorizer
    and mean imputation with missing-value indicators. All steps are fit on
    training rows only.

    :param clf_info: how to construct the classifier
    :param categorical: whether the features are a data frame with categories
    :return: unfitted StampedPipeline
    """
    from importlib import import_module

    single = not isinstance(clf_info[0], (list, tuple))

    def to_instance(module, name, params=None, param_grid=None):
        params = _update_params(module, name, params or {}, single)
        clf = getattr(import_module(module), name)(**params)
        if param_grid is not None:
            from sklearn.model_selection import GridSearchCV

            clf = GridSearchCV(clf, param_grid=param_grid)
        return clf

    if not single:
        return StampedPipeline([(step[1], to_instance(*step)) for step in clf_info])

    from sklearn.preprocessing import StandardScaler

    steps = [("std", StandardScaler()), (clf_info[1], to_instance(*clf_info))]
    if categorical:
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder
        from skrub import StringEncoder, TableVectorizer

        # No drop="if_binary" (skrub's default): it would encode a category
        # first seen in the test split as the reference category.
        vectorizer = TableVectorizer(
            low_cardinality=OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            high_cardinality=StringEncoder(random_state=0),
        )
        imputer = SimpleImputer(add_indicator=True)
        steps = [("vectorize", vectorizer), ("impute", imputer)] + steps
    return StampedPipeline(steps)


def _split_units(y, groups):
    """What random splits draw: rows, or whole groups if rows share groups.

    :return: a list with the rows of each unit, and the label of each unit (None
        if rows of one group have different labels)
    """
    import numpy as np

    y = np.ravel(y)
    if groups is None or len(set(groups)) == len(y):
        return list(np.arange(len(y))[:, None]), y
    _, first, member = np.unique(groups, return_index=True, return_inverse=True)
    rows = [np.flatnonzero(member == unit) for unit in range(len(first))]
    same = np.array_equal(y[first][member], y)
    return rows, y[first] if same else None


def _unit_rows(rows, units):
    """Sorted rows of the given units."""
    import numpy as np

    return np.sort(np.concatenate([rows[unit] for unit in units]))


def _stratified_splits(n_splits, test_size, Y, groups, random_state):
    """Random splits with the same proportion of each class in the test units."""
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.utils.multiclass import type_of_target

    rows, labels = _split_units(Y, groups)
    if labels is None:
        raise ValueError("stratify needs one label per group")
    if type_of_target(labels) not in ("binary", "multiclass"):
        raise ValueError("stratify needs a target with classes")
    splitter = StratifiedShuffleSplit(
        n_splits=n_splits, test_size=test_size, random_state=random_state
    )
    return [
        (_unit_rows(rows, train), _unit_rows(rows, test))
        for train, test in splitter.split(labels, labels)
    ]


def gen_splits(n_splits, test_size, X, Y, groups=None, random_state=0, stratify=False):
    """Generate train-test splits for the data.

    Uses GroupShuffleSplit from scikit-learn

    :param n_splits: Number of splits
    :param test_size: fractional test size
    :param X: Sample feature data
    :param Y: Sample target data
    :param groups: Grouping of sample data for shufflesplit
    :param random_state: randomization for shuffling (default 0)
    :param stratify: whether to keep class proportions the same across splits. If
        rows share groups, groups are drawn in proportion to their class. "auto"
        does so where possible and otherwise splits at random.
    :return: splits, indices to splits, and the realized mean test/train
        sample-count ratio across those splits (used by report.py's
        between-model significance test; computed from the actual split
        arrays rather than from `test_size` directly since GroupShuffleSplit
        selects whole groups, so the realized sample-level ratio can differ
        from the nominal fraction when group sizes are uneven)
    """
    from sklearn.model_selection import GroupShuffleSplit

    train_test_splits = None
    if stratify:
        try:
            train_test_splits = _stratified_splits(
                n_splits, test_size, Y, groups, random_state
            )
        except ValueError as e:
            if stratify != "auto":
                raise
            import warnings

            warnings.warn(f"The splits are not stratified: {e}")
    if train_test_splits is None:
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
    steps = pipe.steps if hasattr(pipe, "steps") else pipe.estimator.steps
    final_step_name = steps[-1][0]
    try:
        pipe.fit(X, y, **{f"{final_step_name}__sample_weight": weights})
    except TypeError as e:
        import warnings

        warnings.warn(
            f"balance_target is set, but {steps[-1][1]} does not accept "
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
    groups=None,
    revised_statistics=False,
    tuning_scoring=None,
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
    :param groups: grouping of the samples, used when tuning
    :param revised_statistics: whether to tune the whole pipeline and to keep
        decision scores of models without predict_proba
    :param tuning_scoring: scikit-learn scoring name for that tuning
    :return: outputs, trained classifier with sample indices
    """
    import numpy as np

    train_index, test_index = train_test_split[split_index]
    y = y.ravel()
    X = _model_input(X)
    if permute:
        # Seeded by split_index so the permuted-label null model is
        # reproducible across runs (and so pydra's result caching, which
        # hashes task inputs, actually reflects what was computed).
        y_train = y[np.random.RandomState(split_index).permutation(train_index)]
    else:
        y_train = y[train_index]
    # The split index as seed makes runs repeatable while the splits still
    # reflect the randomness of the learning algorithm.
    pipe = _fit_pipeline(
        clf_info,
        _take(X, train_index),
        y_train,
        split_index,
        balance_target,
        target_n_bins,
        None if groups is None else np.asarray(groups)[train_index],
        revised_statistics,
        tuning_scoring,
    )
    predicted = pipe.predict(_take(X, test_index))
    try:
        predicted_proba = pipe.predict_proba(_take(X, test_index))
    except AttributeError:
        predicted_proba = None
    output = (y[test_index], predicted, predicted_proba)
    if revised_statistics and predicted_proba is None:
        if hasattr(pipe, "decision_function"):
            output += (pipe.decision_function(_take(X, test_index)),)
    return output, (pipe, train_index, test_index)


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


# Probability metrics that use only the order of the scores, so that a
# decision_function serves as well as a probability.
_RANK_METRICS = {"roc_auc_score", "average_precision_score"}


def _probability_score(metric, metric_func, y_true, proba, classes):
    """Score predicted probabilities, for two or more classes.

    ROC AUC and average precision with more than two classes are the unweighted
    mean over classes, each against all others. The score is NaN where the
    metric is undefined because of the classes present in the split.
    """
    import numpy as np
    from sklearn.preprocessing import label_binarize

    if classes is None:
        return metric_func(y_true, proba[:, 1])
    present = set(np.unique(y_true))
    if len(classes) < 2 or not present <= set(classes):
        return np.nan  # the training rows lacked a class
    if metric in _RANK_METRICS and len(present) < len(classes):
        return np.nan  # the test rows lack a class
    if len(classes) > 2 and metric in _RANK_METRICS:
        return metric_func(label_binarize(y_true, classes=classes), proba)
    if len(classes) > 2:
        return metric_func(y_true, proba, labels=classes)
    if metric in ("log_loss", "top_k_accuracy_score"):
        return metric_func(y_true, proba[:, 1], labels=classes)
    if metric == "brier_score_loss":
        return metric_func(y_true, proba[:, 1], pos_label=classes[1])
    return metric_func(y_true == classes[1], proba[:, 1])


def calc_metric(output, metrics, classes=None):
    """Calculate the scores for the predicted outputs

    :param output: true, predicted output
    :param metrics: list of metrics to evaluate
    :param classes: classes the model was trained on, in the order of its
        predicted probabilities
    :return: list of scores and pass the output
    """
    score = []
    for metric in metrics:
        metric_mod = __import__("sklearn.metrics", fromlist=[metric])
        metric_func = getattr(metric_mod, metric)
        if metric in _PROBABILITY_METRICS:
            if output[2] is not None:
                score.append(
                    _probability_score(
                        metric, metric_func, output[0], output[2], classes
                    )
                )
                continue
            if metric in _RANK_METRICS and len(output) > 3 and output[3].ndim == 1:
                score.append(metric_func(output[0], output[3]))
                continue
            import warnings

            warnings.warn(
                f"{metric} expects predicted probabilities, but this "
                "pipeline's final estimator does not implement "
                "predict_proba; falling back to hard predicted labels, "
                "which can badly misrepresent this metric. For ranking metrics, "
                'the spec option "revised_statistics": true uses the '
                "decision_function instead."
            )
        score.append(metric_func(output[0], output[1]))
    return score, output


def _shuffle_labels(y, groups, seed):
    """Shuffle labels, moving them between groups if each group has one label."""
    import warnings

    import numpy as np

    rng = np.random.RandomState(seed)
    rows, labels = _split_units(y, groups)
    if labels is None:
        if seed == 0:  # once for the whole test
            warnings.warn(
                "Labels differ within groups, so the permutation test shuffles rows. "
                "Its p-values are too small if labels are more alike within groups."
            )
        return rng.permutation(y)
    shuffled = np.empty_like(y)
    for unit, label in zip(rows, rng.permutation(labels)):
        shuffled[unit] = label
    return shuffled


def permuted_mean_score(
    X, y, groups, permutation, metrics, clf_info, split_options, fit_options
):
    """Repeat the whole evaluation once with shuffled labels.

    One shuffle applies to the training and test rows of every split, so the
    mean score has the distribution that the data model's mean score would have
    if features and labels were unrelated.

    :param permutation: number of this shuffle, used as its seed
    :param split_options: keyword arguments of `gen_splits`
    :param fit_options: keyword arguments of `train_test_kernel`
    :return: mean score over splits for each metric
    """
    import warnings

    import numpy as np

    y = _shuffle_labels(np.ravel(y), groups, permutation)
    with warnings.catch_warnings():
        # the data model has already given the same warnings
        warnings.simplefilter("ignore")
        # stratified splits depend on the labels, so they are drawn again
        splits, split_indices, _ = gen_splits(X=X, Y=y, groups=groups, **split_options)
        scores = []
        for split_index in split_indices:
            output, model = train_test_kernel(
                X, y, splits, split_index, clf_info, False, groups=groups, **fit_options
            )
            classes = getattr(model[0], "classes_", None)
            scores.append(calc_metric(output, metrics, classes)[0])
    return [mean_of_defined(column) for column in zip(*scores)]


def mean_of_defined(scores):
    """Mean of the defined scores, or NaN if under half of them are defined."""
    import numpy as np

    scores = np.asarray(scores, dtype=float)
    defined = scores[np.isfinite(scores)]
    return np.nan if too_few_defined(scores) else defined.mean()


def too_few_defined(scores):
    """Whether fewer than half of the scores, or none, are defined."""
    import numpy as np

    return np.isfinite(scores).sum() < max(1, len(scores) / 2)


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
        _take(X, test_index),
        y[test_index].ravel(),
        scoring=permutation_importance_scoring,
        n_repeats=permutation_importance_n_repeats,
        random_state=0,
    )
    permutation_feature_importance = results.importances_mean
    return permutation_feature_importance


def _encode_categories(X):
    """Represent a data frame as numbers, with a function to undo it."""
    import numpy as np
    import pandas as pd

    categories = {
        c: X[c].cat.categories
        for c in X.columns
        if isinstance(X[c].dtype, pd.CategoricalDtype)
    }
    codes = np.column_stack(
        [X[c].cat.codes if c in categories else X[c] for c in X.columns]
    ).astype(float)

    def decode(values):
        columns = {}
        for i, c in enumerate(X.columns):
            columns[c] = values[:, i]
            if c in categories:
                columns[c] = pd.Categorical.from_codes(
                    values[:, i].astype(int), categories=categories[c]
                )
        return pd.DataFrame(columns)

    return codes, decode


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
    import numpy as np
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

    if hasattr(X, "iloc"):
        # KernelSHAP needs numbers: explain category codes and decode them
        # before predicting. Averaging codes (k-means) would be meaningless, so
        # the background is a sample of real training rows.
        codes, decode = _encode_categories(X)
        background = shap.sample(codes[train_index], 50, random_state=0)
        explainer = shap.KernelExplainer(lambda x: predict_fn(decode(x)), background)
        X = codes
    else:
        explainer = shap.KernelExplainer(predict_fn, shap.kmeans(X[train_index], 5))
    # KernelExplainer draws from numpy's global generator
    state = np.random.get_state()
    np.random.seed(0)
    try:
        return explainer.shap_values(
            X[test_index], nsamples=nsamples, l1_reg=l1_reg, silent=True
        )
    finally:
        np.random.set_state(state)


def create_model(
    X,
    y,
    clf_info,
    permute,
    balance_target=False,
    target_n_bins=10,
    groups=None,
    revised_statistics=False,
    tuning_scoring=None,
):
    """Train a model with all the data

    :param X: Input features
    :param y: Target variables
    :param clf_info: how to construct the classifier
    :param permute: whether to run it in permuted mode or not
    :param balance_target: whether to fit with inverse target-frequency
        sample weights, to counter a skewed/imbalanced target
    :param target_n_bins: number of bins to discretize a continuous target
        into when computing balance_target weights
    :param groups: grouping of the samples, used when tuning
    :param revised_statistics: whether to tune the whole pipeline
    :param tuning_scoring: scikit-learn scoring name for that tuning
    :return: training error, classifier
    """
    import numpy as np

    X = _model_input(X)
    y = y.ravel()
    if permute:
        # Seeded for reproducibility, same rationale as train_test_kernel.
        y_fit = y[np.random.RandomState(0).permutation(len(y))]
    else:
        y_fit = y
    pipe = _fit_pipeline(
        clf_info,
        X,
        y_fit,
        0,
        balance_target,
        target_n_bins,
        groups,
        revised_statistics,
        tuning_scoring,
    )
    predicted = pipe.predict(X)
    return (y, predicted), pipe
