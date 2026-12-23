#!/usr/bin/env python

import dataclasses
import hashlib
import itertools
import os
import typing as ty
import warnings

import pandas as pd
from fileformats.generic import File
from pydra.compose import python, workflow
from pydra.engine import Submitter
from sklearn.base import is_classifier

from . import lgr
from .report import gen_report
from .tasks import (
    Data,
    _split_units,
    build_pipeline,
    calc_metric,
    create_model,
    gen_splits,
    get_feature_importance,
    get_permutation_importance,
    get_shap,
    permuted_mean_score,
    read_file,
    train_test_kernel,
    unwrap,
)

# --- Pydra task definitions ---


@python.define(
    outputs={"X": ty.Any, "Y": ty.Any, "groups": ty.Any, "feature_names": ty.Any}
)
def ReadFile(
    filename: File,
    x_indices: ty.Any = None,
    target_vars: ty.Any = None,
    group: ty.Any = None,
    categorical_vars: ty.Any = None,
    file_digest: ty.Any = None,
) -> tuple[ty.Any, ty.Any, ty.Any, ty.Any]:
    # file_digest is unused here: as an input, it makes pydra read the file
    # again when its contents change under the same name.
    X, Y, groups, feature_names = read_file(
        filename, x_indices, target_vars, group, categorical_vars
    )
    return Data(X), Data(Y), Data(groups), feature_names


@python.define(
    outputs={
        "splits": ty.Any,
        "split_indices": ty.Any,
        "test_train_ratio": ty.Any,
    }
)
def GenSplits(
    n_splits: int,
    test_size: float,
    X: ty.Any,
    Y: ty.Any,
    groups: ty.Any = None,
    stratify: ty.Any = False,
) -> tuple[ty.Any, ty.Any, ty.Any]:
    return gen_splits(
        n_splits, test_size, unwrap(X), unwrap(Y), unwrap(groups), stratify=stratify
    )


@python.define(outputs={"output": ty.Any, "model": ty.Any})
def TrainTestKernel(
    X: ty.Any,
    y: ty.Any,
    train_test_split: ty.Any,
    split_index: ty.Any,
    clf_info: ty.Any,
    permute: ty.Any,
    balance_target: bool = False,
    target_n_bins: int = 10,
    groups: ty.Any = None,
    revised_statistics: bool = False,
    tuning_scoring: ty.Any = None,
) -> tuple[ty.Any, ty.Any]:
    return train_test_kernel(
        unwrap(X),
        unwrap(y),
        train_test_split,
        split_index,
        clf_info,
        permute,
        balance_target,
        target_n_bins,
        unwrap(groups),
        revised_statistics,
        tuning_scoring,
    )


@python.define(outputs={"score": ty.Any, "output": ty.Any})
def CalcMetric(output: ty.Any, metrics: ty.Any, model: ty.Any) -> tuple[ty.Any, ty.Any]:
    return calc_metric(output, metrics, getattr(model[0], "classes_", None))


@python.define(outputs={"mean_score": ty.Any})
def PermutedMeanScore(
    X: ty.Any,
    y: ty.Any,
    groups: ty.Any,
    permutation: int,
    metrics: ty.Any,
    clf_info: ty.Any,
    split_options: ty.Any,
    fit_options: ty.Any,
) -> ty.Any:
    return permuted_mean_score(
        unwrap(X),
        unwrap(y),
        unwrap(groups),
        permutation,
        metrics,
        clf_info,
        split_options,
        fit_options,
    )


@python.define(outputs={"feature_importance": ty.Any})
def GetFeatureImportance(
    permute: ty.Any,
    model: ty.Any,
    gen_feature_importance: bool = True,
) -> ty.Any:
    return get_feature_importance(
        permute=permute, model=model, gen_feature_importance=gen_feature_importance
    )


@python.define(outputs={"permutation_importance": ty.Any})
def GetPermutationImportance(
    X: ty.Any,
    y: ty.Any,
    permute: ty.Any,
    model: ty.Any,
    permutation_importance_n_repeats: int = 5,
    permutation_importance_scoring: ty.Any = None,
    gen_permutation_importance: bool = True,
) -> ty.Any:
    return get_permutation_importance(
        unwrap(X),
        unwrap(y),
        permute,
        model,
        permutation_importance_n_repeats,
        permutation_importance_scoring,
        gen_permutation_importance,
    )


@python.define(outputs={"shaps": ty.Any})
def GetShap(
    X: ty.Any,
    permute: ty.Any,
    model: ty.Any,
    gen_shap: bool = False,
    nsamples: ty.Any = "auto",
    l1_reg: ty.Any = "aic",
) -> ty.Any:
    return get_shap(unwrap(X), permute, model, gen_shap, nsamples, l1_reg)


@python.define(outputs={"output": ty.Any, "model": ty.Any})
def CreateModel(
    X: ty.Any,
    y: ty.Any,
    clf_info: ty.Any,
    permute: ty.Any,
    balance_target: bool = False,
    target_n_bins: int = 10,
    groups: ty.Any = None,
    revised_statistics: bool = False,
    tuning_scoring: ty.Any = None,
) -> tuple[ty.Any, ty.Any]:
    return create_model(
        unwrap(X),
        unwrap(y),
        clf_info,
        permute,
        balance_target,
        target_n_bins,
        unwrap(groups),
        revised_statistics,
        tuning_scoring,
    )


# --- Workflow definition ---


@workflow.define(
    outputs={
        "output": ty.Any,
        "score": ty.Any,
        "feature_importance": ty.Any,
        "permutation_importance": ty.Any,
        "shaps": ty.Any,
        "feature_names": ty.Any,
        "model": ty.Any,
        "test_train_ratio": ty.Any,
        "permuted_mean_scores": ty.Any,
    }
)
def MLWorkflow(
    filename: File,
    x_indices: ty.Any,
    target_vars: ty.Any,
    group_var: ty.Any,
    n_splits: int,
    test_size: float,
    clf_info: ty.Any,
    permute: ty.Any,
    metrics: ty.Any,
    gen_feature_importance: bool,
    gen_permutation_importance: bool,
    permutation_importance_n_repeats: int,
    permutation_importance_scoring: ty.Any,
    gen_shap: bool,
    nsamples: ty.Any,
    l1_reg: ty.Any,
    plot_top_n_shap: ty.Any,
    balance_target: bool = False,
    target_n_bins: int = 10,
    categorical_vars: ty.Any = None,
    file_digest: ty.Any = None,
    revised_statistics: bool = False,
    tuning_scoring: ty.Any = None,
    stratify: ty.Any = False,
    n_permutations: int = 0,
) -> tuple[ty.Any, ty.Any, ty.Any, ty.Any, ty.Any, ty.Any, ty.Any, ty.Any, ty.Any]:
    readcsv = workflow.add(
        ReadFile(
            filename=filename,
            x_indices=x_indices,
            target_vars=target_vars,
            group=group_var,
            categorical_vars=categorical_vars,
            file_digest=file_digest,
        ),
        name="readcsv",
    )
    gensplit = workflow.add(
        GenSplits(
            n_splits=n_splits,
            test_size=test_size,
            X=readcsv.X,
            Y=readcsv.Y,
            groups=readcsv.groups,
            stratify=stratify,
        ),
        name="gensplit",
    )
    # Split TrainTestKernel over each bootstrap split index
    fit_clf = workflow.add(
        TrainTestKernel(
            X=readcsv.X,
            y=readcsv.Y,
            train_test_split=gensplit.splits,
            split_index=gensplit.split_indices,
            clf_info=clf_info,
            permute=permute,
            balance_target=balance_target,
            target_n_bins=target_n_bins,
            groups=readcsv.groups,
            revised_statistics=revised_statistics,
            tuning_scoring=tuning_scoring,
        ).split("split_index", split_index=gensplit.split_indices),
        name="fit_clf",
    )
    # Combine CalcMetric results across splits
    metric = workflow.add(
        CalcMetric(
            output=fit_clf.output,
            metrics=metrics,
            model=fit_clf.model,
        ).combine("fit_clf.split_index"),
        name="metric",
    )
    fi = workflow.add(
        GetFeatureImportance(
            permute=permute,
            model=fit_clf.model,
            gen_feature_importance=gen_feature_importance,
        ).combine("fit_clf.split_index"),
        name="feature_importance",
    )
    pi = workflow.add(
        GetPermutationImportance(
            X=readcsv.X,
            y=readcsv.Y,
            permute=permute,
            model=fit_clf.model,
            permutation_importance_n_repeats=permutation_importance_n_repeats,
            permutation_importance_scoring=permutation_importance_scoring,
            gen_permutation_importance=gen_permutation_importance,
        ).combine("fit_clf.split_index"),
        name="permutation_importance",
    )
    shap_node = workflow.add(
        GetShap(
            X=readcsv.X,
            permute=permute,
            model=fit_clf.model,
            gen_shap=gen_shap,
            nsamples=nsamples,
            l1_reg=l1_reg,
        ).combine("fit_clf.split_index"),
        name="shap",
    )
    cm = workflow.add(
        CreateModel(
            X=readcsv.X,
            y=readcsv.Y,
            clf_info=clf_info,
            permute=permute,
            balance_target=balance_target,
            target_n_bins=target_n_bins,
            groups=readcsv.groups,
            revised_statistics=revised_statistics,
            tuning_scoring=tuning_scoring,
        ),
        name="create_model",
    )
    permuted_mean_scores = []
    if n_permutations and not permute:
        permuted_mean_scores = workflow.add(
            PermutedMeanScore(
                X=readcsv.X,
                y=readcsv.Y,
                groups=readcsv.groups,
                metrics=metrics,
                clf_info=clf_info,
                split_options=dict(
                    n_splits=n_splits, test_size=test_size, stratify=stratify
                ),
                fit_options=dict(
                    balance_target=balance_target,
                    target_n_bins=target_n_bins,
                    revised_statistics=revised_statistics,
                    tuning_scoring=tuning_scoring,
                ),
            )
            .split("permutation", permutation=list(range(n_permutations)))
            .combine("permutation"),
            name="permuted_mean_score",
        ).mean_score
    return (
        metric.output,
        metric.score,
        fi.feature_importance,
        pi.permutation_importance,
        shap_node.shaps,
        readcsv.feature_names,
        cm.model,
        gensplit.test_train_ratio,
        permuted_mean_scores,
    )


@dataclasses.dataclass
class WorkflowSpec:
    """Bundles the split workflow task with metadata needed by run_workflow."""

    wf: ty.Any
    cache_dir: ty.Any
    inputs: dict


# Values for the optional spec keys.
SPEC_DEFAULTS = {
    "group_var": None,
    "categorical_vars": None,
    "gen_feature_importance": False,
    "gen_permutation_importance": False,
    "permutation_importance_n_repeats": 5,
    "permutation_importance_scoring": None,
    "gen_shap": False,
    "nsamples": "auto",
    "l1_reg": "aic",
    "plot_top_n_shap": 16,
    "balance_target": False,
    "target_n_bins": 10,
    # The next four change every result. See "Statistics" in the README.
    "revised_statistics": True,
    "tuning_scoring": None,
    "stratify": "auto",
    "n_permutations": None,
}


DEFAULT_PERMUTATIONS = 1000


def _resolve_defaults(inputs):
    """Fill in optional spec keys and settle those that depend on other keys."""
    inputs = {**SPEC_DEFAULTS, **inputs}
    if inputs["tuning_scoring"] and not inputs["revised_statistics"]:
        raise ValueError('tuning_scoring needs "revised_statistics": true')
    if inputs["stratify"] == "auto" and not all(
        is_classifier(build_pipeline(clf_info)) for clf_info in inputs["clf_info"]
    ):
        inputs["stratify"] = False
    if inputs["n_permutations"] is None:
        # A null model was requested, and the test is valid.
        wanted = True in inputs["permute"]
        if wanted and inputs["group_var"] is not None:
            columns = [inputs["group_var"], *inputs["target_vars"]]
            data = pd.read_csv(inputs["filename"], usecols=columns)
            _, labels = _split_units(data[columns[1]].values, data[columns[0]].values)
            if labels is None:
                wanted = False
                warnings.warn(
                    "The target varies within groups, so models are compared with "
                    "chance by a corrected t-test instead of a permutation test."
                )
        inputs["n_permutations"] = DEFAULT_PERMUTATIONS if wanted else 0
    if inputs["n_permutations"] and False in inputs["permute"]:
        fits = inputs["n_permutations"] * inputs["n_splits"] * len(inputs["clf_info"])
        lgr.info(
            "The permutation test fits %d pipelines. "
            'Set "n_permutations" to change this.',
            fits,
        )
    return inputs


def gen_workflow(inputs, cache_dir=None, cache_locations=None):
    """Build the ML workflow split over clf_info × permute combinations.

    Returns a WorkflowSpec that can be passed to run_workflow.
    """
    inputs = _resolve_defaults(inputs)
    clf_infos = inputs["clf_info"]
    permutes = inputs["permute"]
    # tasks run in their own folders, so a relative name would not be found
    filename = os.path.abspath(inputs["filename"])
    with open(filename, "rb") as fp:
        file_digest = hashlib.file_digest(fp, "sha256").hexdigest()
    # Construct with a placeholder scalar for clf_info/permute; .split() overrides them.
    wf = MLWorkflow(
        filename=filename,
        x_indices=inputs["x_indices"],
        target_vars=inputs["target_vars"],
        group_var=inputs["group_var"],
        n_splits=inputs["n_splits"],
        test_size=inputs["test_size"],
        clf_info=clf_infos[0],
        permute=permutes[0],
        metrics=inputs["metrics"],
        gen_feature_importance=inputs["gen_feature_importance"],
        gen_permutation_importance=inputs["gen_permutation_importance"],
        permutation_importance_n_repeats=inputs["permutation_importance_n_repeats"],
        permutation_importance_scoring=inputs["permutation_importance_scoring"],
        gen_shap=inputs["gen_shap"],
        nsamples=inputs["nsamples"],
        l1_reg=inputs["l1_reg"],
        plot_top_n_shap=inputs["plot_top_n_shap"],
        balance_target=inputs["balance_target"],
        target_n_bins=inputs["target_n_bins"],
        categorical_vars=inputs["categorical_vars"],
        file_digest=file_digest,
        revised_statistics=inputs["revised_statistics"],
        tuning_scoring=inputs["tuning_scoring"],
        stratify=inputs["stratify"],
        n_permutations=inputs["n_permutations"],
    ).split(["clf_info", "permute"], clf_info=clf_infos, permute=permutes)
    return WorkflowSpec(wf=wf, cache_dir=cache_dir, inputs=inputs)


def _format_results(result, clf_infos, permutes):
    """Adapt pydra 1.0 SplitOutputs into the list-of-(params, result) format
    expected by gen_report."""

    class _Output:
        pass

    class _Result:
        output = None

    formatted = []
    for i, (clf_info, permute) in enumerate(itertools.product(clf_infos, permutes)):
        params = {"ml_wf.clf_info": clf_info, "ml_wf.permute": permute}
        r = _Result()
        r.output = _Output()
        r.output.score = result.outputs.score[i]
        r.output.output = result.outputs.output[i]
        r.output.feature_importance = result.outputs.feature_importance[i]
        r.output.permutation_importance = result.outputs.permutation_importance[i]
        r.output.shaps = result.outputs.shaps[i]
        r.output.feature_names = result.outputs.feature_names[i]
        r.output.permuted_mean_scores = result.outputs.permuted_mean_scores[i]
        r.output.model = result.outputs.model[i]
        formatted.append((params, r))
    return formatted


def run_workflow(spec, worker, worker_args, specfile="localspec"):
    """Execute the workflow and generate reports.

    Parameters
    ----------
    spec : WorkflowSpec
        Returned by gen_workflow.
    worker : str
        Pydra worker name (e.g. 'cf', 'debug', 'dask').
    worker_args : dict
        Arguments forwarded to the worker (e.g. {'n_procs': 4}).
    specfile : str
        Base name used for the output directory.

    Returns
    -------
    pydra.engine.result.Result
        The raw pydra result with SplitOutputs.
    """
    wf = spec.wf
    cache_dir = spec.cache_dir
    inputs = spec.inputs

    cwd = os.getcwd()
    with Submitter(
        worker=worker,
        cache_root=cache_dir,
        **worker_args,
    ) as sub:
        # Without raise_errors a failed run returns empty outputs, and the report
        # fails later with an unrelated message.
        result = sub(wf, raise_errors=True)
    os.chdir(cwd)

    import datetime
    import pickle as pk

    timestamp = datetime.datetime.utcnow().isoformat()
    timestamp = timestamp.replace(":", "").replace("-", "")
    result_dir = f"out-{os.path.basename(specfile)}-{timestamp}"
    os.makedirs(result_dir)
    os.chdir(result_dir)

    with open(f"results-{timestamp}.pkl", "wb") as fp:
        pk.dump(result, fp)

    clf_infos = inputs["clf_info"]
    permutes = inputs["permute"]
    formatted = _format_results(result, clf_infos, permutes)
    # Every (clf_info, permute) combination shares the same GenSplits call
    # (fixed random_state=0), so the realized test/train ratio is identical
    # across all of them; any one entry is representative.
    test_train_ratio = result.outputs.test_train_ratio[0]
    gen_report(
        formatted,
        prefix="ml_wf",
        metrics=inputs["metrics"],
        test_train_ratio=test_train_ratio,
        gen_shap=inputs["gen_shap"],
        plot_top_n_shap=inputs["plot_top_n_shap"],
        revised_statistics=inputs["revised_statistics"],
    )
    os.chdir(cwd)
    return result
