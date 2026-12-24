# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Install for development (using uv)
```bash
uv venv .venv
uv pip install -e ".[dev]"
```

pydra is pinned to a commit in `[tool.uv.sources]` (the engine senselab vendors on its
`2x/phase-4` branch; see `senselab_core/vendor/pydra/SOURCE.json` there).

### Run tests
```bash
uv run pytest pydra_ml -s
uv run pytest pydra_ml/tests/test_classifier.py -s
uv run pytest pydra_ml/tests/test_sharp.py -s
# Single test
uv run pytest pydra_ml/tests/test_classifier.py::test_classifier -s
uv run pytest pydra_ml/tests/test_classifier.py::test_regressor -s
```
The `-s` flag is required because pytest's default stdout capture can interfere with matplotlib/seaborn output.
`test_sharp.py` runs Monte Carlo calibration checks and is slower (tens of seconds) than
`test_classifier.py`.

### Linting and formatting
```bash
pre-commit run --all-files
```

### Run the CLI
```bash
pydraml -s specification.json -p cf "n_procs=1"
pydraml -s specification.json -p dask "address=tcp://host:8786"
```

## Architecture

**pydra-ml** compares multiple scikit-learn classifiers/regressors across bootstrap splits using Pydra as the dataflow execution engine. The pipeline builds a DAG, executes it with caching, then generates reports.

### Module responsibilities

- **`tasks.py`** — Pure Python functions wrapped as Pydra tasks: `read_file`, `gen_splits`, `train_test_kernel`, `calc_metric`, `get_feature_importance`, `get_permutation_importance`, `get_shap`, `create_model`. `build_pipeline` turns a `clf_info` entry into a pipeline and is the only place that does so. `_split_units` decides what random splits draw: rows, or whole groups.

- **`classifier.py`** — Builds and runs the Pydra workflow DAG (`gen_workflow`, `run_workflow`). The workflow splits on `clf_info` (one per classifier) and `permute` (true/false for null models), runs tasks in parallel, then combines results.

- **`report.py`** — Post-processing: generates violin plots, pairwise statistical comparison heatmaps (corrected resampled t-test between models, permutation test against chance), performance tables (median + 95% CI), and SHAP summary plots/CSVs. Classification uses TP/TN/FP/FN quadrant analysis; regression uses quartile analysis.

- **`cli.py`** — Click-based CLI. Parses the JSON spec file, validates it, then calls `gen_workflow` / `run_workflow`.

- **`sharp_test.py`** — Standalone, **experimental** SHARP score test for two models. Not part of
  the pydra workflow; call `sharp_compare`, or `split_half_repeated_cv` and `sharp_test`. Fits and
  scores through `train_test_kernel` and `calc_metric`. Checked against the reference values of the
  authors' `sharp-cv` package. If you change the estimator, rerun the simulations and update the
  calibration table in the module docstring.

### Data flow

1. **Input**: JSON spec file specifying CSV path, feature indices, target variable, classifiers, metrics, and options.
2. **Workflow**: `read_file → gen_splits → fit_clf → calc_metric` with optional `get_feature_importance / get_permutation_importance / get_shap / create_model` branches.
3. **Output**: Written to `out-{specfile}-{timestamp}/` — pickled results, PNG violin/heatmap plots, performance CSV tables, and SHAP CSVs/plots.

### Pydra 1.0 patterns used

- Tasks are defined with `@python.define` from `pydra.compose.python` with typed inputs/outputs.
- The workflow is defined with `@workflow.define` from `pydra.compose.workflow`.
- `.split("field", field=values)` creates parallel executions; outer split on `["clf_info", "permute"]` runs one workflow per combination, inner split on `split_index` parallelises bootstrap splits.
- `.combine("nodename.fieldname")` is a cross-node combiner: downstream tasks collect per-split results into a list.
- Splitting on a lazy output (`split_index=gensplit.split_indices`) works when the output type is `list[T]` or `ty.Any`.
- `workflow.add(task, name="node_name")` inside `@workflow.define` functions adds nodes and returns lazy output proxies; explicit names are required for cross-node combiners.
- `Submitter(worker="debug", cache_root=path)` runs synchronously for testing; `worker="cf"` for parallel production use.
- `gen_workflow()` returns a `WorkflowSpec` dataclass (not the pydra task directly) to bundle the cache dir and inputs metadata needed by `run_workflow`.

### Passing data between tasks

- Wrap arrays and data frames in `tasks.Data` before returning them from a task, and call
  `unwrap` in the task that uses them. pydra compares inputs with `!=` when it reports a
  failed task; a bare array breaks that and leaves the run waiting forever.
- Estimators are identified to pydra by a content digest of their class, parameters and
  fitted state (`tasks._fit_digest`). `_fit_pipeline` stores it as `fit_digest_` once fitting
  is done; `StampedPipeline` (what `build_pipeline` returns) drops it on every fit and in
  `set_params`. Refitting a single step in place does not drop it.
- Features are a float array, or a data frame with float and category columns when the
  spec sets `categorical_vars`.

### Classifier specification format (JSON)

```json
{
  "clf_info": [
    ["sklearn.module", "ClassName"],
    ["sklearn.module", "ClassName", {"param": value}],
    [["sklearn.module1", "Step1"], ["sklearn.module2", "Step2"]]
  ],
  "permute": [true, false],
  "metrics": ["roc_auc_score", "accuracy_score"],
  "gen_shap": true,
  "gen_feature_importance": false,
  "gen_permutation_importance": false,
  "balance_target": false,
  "target_n_bins": 10
}
```

Classifiers are dynamically instantiated via `__import__()`. A nested list is built into an
`imblearn.pipeline.Pipeline` (a superset of `sklearn.pipeline.Pipeline`), so steps can mix
regular transformers with imbalanced-learn samplers (e.g. `imblearn.over_sampling.SMOTE`),
which only implement `fit_resample`, not `transform`.

`balance_target`/`target_n_bins` (both optional, default `false`/`10`) fit with sample
weights inversely proportional to target frequency — a classification target is weighted
by exact inverse class frequency, a continuous regression target is binned into
`target_n_bins` bins first (see `tasks._target_sample_weights`). This is the
imbalanced-learn-independent, regression-friendly alternative to resampling.

Defaults that affect every result: `revised_statistics` is true, `stratify` is `"auto"`, and the
comparison with chance uses 1000 permutations (`n_permutations`). `classifier._resolve_defaults`
turns these into concrete settings. `"revised_statistics": false, "stratify": false,
"n_permutations": 0` gives the older results, so keep that combination working. Set a small
`n_permutations` in tests.

### Code style

- Formatting: **black** (default line length)
- Linting: **flake8** (max 99 chars, config in `.flake8`; excludes `__init__.py` and `tests/`)
- Imports: **isort** (Black profile)
- Logging: controlled via `PYDRAML_LOG_LEVEL` environment variable
