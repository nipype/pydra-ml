[![Python package](https://github.com/nipype/pydra-ml/workflows/Python%20package/badge.svg?branch=master)](https://github.com/nipype/pydra-ml/actions?query=workflow%3A%22Python+package%22)

# pydra-ml

Pydra-ML is a demo application that leverages [Pydra](https://github.com/nipype/pydra)
together with [scikit-learn](https://scikit-learn.org) to perform model comparison
across a set of classifiers. The intent is to use this as an application to make
Pydra more robust while allowing users to generate classification reports more
easily. This application leverages Pydra's powerful splitters and combiners to
scale across a set of classifiers and metrics. It will also use Pydra's caching
to:

1. Efficiently train models on repeated random train-test splits (with k-fold cross-validation performed in inner loop for hyperparameter tuning)

2. **Compare *some* scikit-learn pipelines** in addition to base
  classifiers (i.e., showing the distribution of performance of different models side-by-side).

  ![alt text](https://github.com/danielmlow/pydra-ml/blob/master/examples/test-roc_auc_score-example.png?raw=true)
  The distribution of performance from models trained on true labels (blue) and trained on permuted labels (orange) over 50 train-test splits.


  ![alt text](https://github.com/danielmlow/pydra-ml/blob/master/examples/test_performance_with_null_roc_auc_score.png?raw=true)
  Median performance across 50 train-test splits (95% interval across splits; median performance of null model)


3. Save models and **not redo model training and evaluation** when new metrics are added, or when
number of iterations (`n_splits`) is increased. Just change spec file and it will use stored models to save time.

4. Output report three types of **feature importance** methods:
- (1) standard feature importance methods for some models form sklearn (e.g., `coef_` for linear models, `feature_importances_` for tree-based models), *NOT FULLY TESTED*
- (2) sklearn's [permutation_importance](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html) (model agnostic, available for all models), *NOT FULLY TESTED*
- (3) [Kernel SHAP](https://github.com/slundberg/shap) feature importance (model agnostic, available for all models)

    ![alt text](https://github.com/danielmlow/pydra-ml/blob/master/examples/shap_example.png?raw=true)

    Each train-test split of the data may create its own model (e.g., different weights or best hyperparameters). For each split, we take the average of the absolute SHAP values across all test predictions. We then compute the average SHAP values across all splits.





### Installation

pydraml requires Python 3.11+.

```
pip install pydra-ml
```

For the pydra version that this package is developed with, use uv, which follows the pin in
`[tool.uv.sources]` in `pyproject.toml`. pip does not.

```
uv pip install "pydra-ml @ git+https://github.com/nipype/pydra-ml@master"
```

## CLI usage

This repo installs `pydraml` a CLI to allow usage without any programming.

To test the CLI for a classification example, copy the `pydra_ml/tests/data/breast_cancer.csv` and
`examples/classification_cancer_short-spec.json` to a folder and run or run within in `examples/` folder.

```
$ pydraml -s classification_cancer_short-spec.json
```

For now, gen_feature_importance and gen_permutation_importance only are working with linear models. We need to test on other models, pipelines including ones with hyperparameter tuning:
```
$ pydraml -s classification_cancer_toy-spec.json
```


To check a regression example, copy the `pydra_ml/tests/data/diabetes_table.csv` and
`examples/regression_diabetes_spec.json` to a folder and run or run within in `examples/` folder.

```
$ pydraml -s regression_diabetes_spec.json
```

For each case pydra-ml will generate a result folder `out-{spec_file_name}-{timestamp}/` that contains figures and tables comparing each model and their important features together with a
pickled results file containing all the scores from the model evaluations (see **Output** section below)

```
$ pydraml --help
Usage: pydraml [OPTIONS]

Options:
  -s, --specfile PATH   Specification file to use  [required]
  -p, --plugin TEXT...  Pydra plugin to use  [default: cf, n_procs=1]
  -c, --cache TEXT      Cache dir  [default:
                        /Users/satra/software/sensein/pydra-ml/cache-wf]

  --help                Show this message and exit.
```

With the plugin option you can use local multiprocessing

```
$ pydraml -s ../classification_cancer_short-spec.json -p cf "n_procs=8"
```

or execution via dask, which needs a separate `pydra-workers-dask` plugin for your pydra version.

```
$ pydraml -s ../classification_cancer_short-spec.json -p dask "address=tcp://192.168.1.154:8786"
```

## Current specification

The current specification is a JSON file as shown in the example below. It needs
to contain all the fields described here. For datasets with many features, you
will want to generate `x_indices` programmatically.

- *filename*: Absolute path to the CSV file containing data. Can contain a column,
  named `group` to support `GroupShuffleSplit`, else each sample is treated as a
  group.
- *x_indices*: Numeric (0-based) or string list of column names to use as input features. Careful with not including output or target variables here.
- *categorical_vars* (optional): feature columns that hold categories, or `"auto"`. See
  **Categorical columns** below.
- *target_vars*: String list of target variable (at present only one is supported)
- *group_var*: String to indicate column to use for grouping
- *n_splits*: Number of shuffle split iterations to use
- *test_size*: Fraction of data to use for test set in each iteration
- *clf_info*: List of scikit-learn classifiers to use.
- *permute*: List of booleans to indicate whether to generate a null model with permuted labels aka permutation test (set to true) or not (set to false)
- *gen_feature_importance*: Boolean indicating whether unique feature importance method should be generated for each model if available (e.g., `coef_` for linear models, `feature_importances_` for tree-based models) *NOT FULLY TESTED: set to false*
- *gen_permutation_importance*: Boolean indicating whether permutation_importance values are generated (model agnostic, available for all models) *NOT FULLY TESTED: set to false*
- *gen_shap*: Boolean indicating whether shap values are generated (model agnostic, available for all models)
- *nsamples*: Number of samples to use for shap estimation, use integer or the "auto" setting uses `nsamples = 2 * X.shape[1] + 2048`.
- *l1_reg*: Type of regularizer to use for shap estimation
- *plot_top_n_shap*: Number or proportion of top shap values to plot (e.g., 16
or 0.1 for top 10%). Set to 1.0 (float) to plot all features or 1 (int) to plot
top first feature.
- *metrics*: scikit-learn metric to use
- *balance_target* (optional, default `false`): Boolean indicating whether to fit with
  sample weights inversely proportional to target frequency, to counter a skewed or
  imbalanced target. Works for both classification and regression targets (a
  continuous regression target is binned first — see `target_n_bins`). Silently falls
  back to an unweighted fit (with a warning) for classifiers/regressors whose `fit()`
  doesn't accept `sample_weight`.
- *target_n_bins* (optional, default `10`): Number of bins to discretize a continuous
  target into when computing `balance_target` weights. Ignored if the target already
  has fewer unique values than this (e.g. a classification target), in which case
  weights are the exact inverse class frequency instead.

## Categorical columns

List the feature columns that hold categories in `categorical_vars`, by name or by
0-based position in the file. They must also be in `x_indices`.

```json
"x_indices": ["age", "bmi", "site", "stage"],
"categorical_vars": ["site", "stage"]
```

Use `"categorical_vars": "auto"` to select every feature column that is not numeric.
Categories stored as numbers, such as a stage coded 1 to 4, must be listed by name.

- **A single model**, such as `["sklearn.svm", "SVC", {}]`, is placed after
  [skrub](https://skrub-data.org)'s `TableVectorizer`, mean imputation with
  missing-value indicators, and scaling. Columns with fewer than 40 categories are
  one-hot encoded; columns with more are encoded from the text of their labels.
- **A list of steps** is used as written and receives a data frame, so its first step
  must handle categories, for example `["skrub", "TableVectorizer"]`.
- Every step is fit on the training rows of each split. A category that appears only in
  the test rows is encoded as all zeros.
- A missing category is encoded as its own level. pandas reads labels such as `NA`,
  `None` and `null` in the CSV as missing.
- SHAP and permutation importance are reported per original column. For data with
  categories, SHAP uses up to 50 training rows as its background.
- `feature_importance` (`coef_` and similar) has one value per encoded column. Get their
  names from the fitted pipeline with `pipeline[:-1].get_feature_names_out()`.

Without `categorical_vars`, the features are passed to the models unchanged, as before.
See `examples/classification_mixed_spec.json`.

## Statistics

Version 1.0 changed the default statistics, so results differ from those of earlier
versions. To get the older ones, set:

```json
"revised_statistics": false,
"stratify": false,
"n_permutations": 0
```

Results still differ for models with a `random_state` that the spec leaves unset, which were
not repeatable before.

### Corrections

`revised_statistics` changes six calculations:

| Calculation | `false` | `true` (default) |
| --- | --- | --- |
| Data model against null model | Mean score against the null model's scores in single splits. Very conservative. | One-sided corrected t-test on the per-split differences, with a Holm correction across models. Used where the permutation test is not. |
| Holm correction between models | Each pair is counted twice. | Each pair is counted once. |
| 95% interval across splits | The median is added to the scores before the percentiles are taken. | Percentiles of the scores alone. |
| ROC AUC and average precision without `predict_proba` | Computed from predicted labels. | Computed from `decision_function`. |
| Grid search in one step of a list | Tunes that step on rows that earlier steps already changed. | Tunes the whole pipeline and keeps the rows of a group in the same fold. Scores with `tuning_scoring`, or else with balanced accuracy if a step resamples. |
| SHAP summaries | Multiplied by the accuracy of each split, or by its explained variance for regression. | Not multiplied. |

The revised comparison with the null model is also saved in the statistics pickle of every
run, under `null_model_test`.

### Permutation test

By default, the labels are shuffled 1000 times (`n_permutations`). Each time, every model is
fit and scored on all splits, and the mean score is kept. The p-value is the share of these
means that reach the mean score of the data model, counting the data model itself (Ojala &
Garriga, 2010). It replaces the comparison with chance on the diagonal of the statistics
figure, with a Holm correction across models.

- The smallest possible p-value is `1 / (n_permutations + 1)`.
- Each model needs `n_permutations * n_splits` extra fits: 50,000 with 50 splits. The number
  is shown when a run starts.
- The example specs use 20 permutations to stay fast. Use at least 1000 for results you
  report.
- If every group has a single label, labels are shuffled between groups.
- If labels vary within groups, the test is not valid: p-values are too small if labels are
  more alike within groups (15% false positives at the 0.05 level in one simulation). The
  corrected t-test is then used instead, unless the spec sets `n_permutations`.

### Undefined scores

ROC AUC and average precision are undefined when the test rows lack a class. These splits are
left out and counted in a warning and in the `splits_used` column of the corrected interval
table. If fewer than half of the splits are defined, tests and intervals are NaN. `stratify`
makes undefined scores less likely.

With more than two classes, both metrics are the unweighted mean over classes, each against
all others.

### Seeds

Steps with a `random_state` that the spec leaves unset are seeded with the split number, and
the final model with 0, so that repeated runs agree.

## `clf_info` specification

This is a list of classifiers from scikit learn and uses an array to encode:

```
- module
- classifier
- (optional) classifier parameters
- (optional) gridsearch param grid
```

when param grid is provided and default classifier parameters are not changed,
then an empty dictionary **MUST** be provided as parameter 3.

This can also be embedded as a list indicating a scikit-learn Pipeline. For
example:

```
 [ ["sklearn.impute", "SimpleImputer"],
   ["sklearn.preprocessing", "StandardScaler"],
   ["sklearn.tree", "DecisionTreeClassifier", {"max_depth": 5}]
  ]
```

Pipeline steps are built into an [imbalanced-learn](https://imbalanced-learn.org)
`Pipeline`, a drop-in superset of scikit-learn's that also accepts samplers (steps
that only implement `fit_resample`, not `transform`). This lets you rebalance the
training data (samplers are skipped at prediction time) as part of the pipeline,
for example with SMOTE:

```
 [ ["imblearn.over_sampling", "SMOTE"],
   ["sklearn.preprocessing", "StandardScaler"],
   ["sklearn.tree", "DecisionTreeClassifier", {"max_depth": 5}]
  ]
```

- *revised_statistics* (optional, default `true`): Boolean indicating whether to use the
  corrections described in **Statistics** below.
- *tuning_scoring* (optional): scikit-learn scoring name for grid searches, such as
  `"roc_auc"`. Needs `revised_statistics`.
- *stratify* (optional, default `"auto"`): Whether to keep the same proportion of each class
  in every split. `"auto"` does so if all models are classifiers and otherwise splits at
  random; `true` raises an error where it is not possible; `false` turns it off. With
  `group_var`, whole groups are drawn, which needs one label per group.
- *n_permutations* (optional, default `1000`): Number of complete runs with shuffled labels
  for the comparison with chance. It applies when `permute` includes `true`. Use a small
  number, or `0`, while testing a spec. See **Permutation test** below.

Alternatively, most scikit-learn classifiers accept a `class_weight` parameter
(e.g., `{"class_weight": "balanced"}`) as a resampling-free way to handle
imbalanced classes. `imbalanced-learn`'s samplers are classification-only (they
reject a continuous target); for a skewed regression target (e.g., rare extreme
values), use the top-level `balance_target` option instead, which weights samples
by inverse target-density rather than resampling.

### Specs written for older scikit-learn releases

These settings were removed from scikit-learn and are translated when a spec is read:

- `penalty` in `LogisticRegression` and `LogisticRegressionCV` becomes `l1_ratio` or `l1_ratios`.
- `normalize` in linear models is dropped with a warning when the model is given on its own,
  because its features are already standardized. In a list of steps it is an error.

A `penalty` inside a grid search must be changed to `l1_ratio` by hand.
`SVC` with `"probability": true` works until scikit-learn 1.11.

## Example specification:

```
{"filename": "breast_cancer.csv",
 "x_indices": ["mean radius", "mean texture", "mean perimeter",
       "mean area", "mean smoothness", "mean compactness",
       "mean concavity", "mean concave points", "mean symmetry",
       "mean fractal dimension", "radius error", "texture error",
       "perimeter error", "area error", "smoothness error",
       "compactness error", "concavity error", "concave points error",
       "symmetry error", "fractal dimension error", "worst radius",
       "worst texture", "worst perimeter", "worst area",
       "worst smoothness", "worst compactness", "worst concavity",
       "worst concave points", "worst symmetry", "worst fractal dimension"],
 "target_vars": ["target"],
 "group_var": null,
 "n_splits": 100,
 "test_size": 0.2,
 "clf_info": [
 ["sklearn.ensemble", "AdaBoostClassifier"],
 ["sklearn.naive_bayes", "GaussianNB"],
 [ ["sklearn.impute", "SimpleImputer"],
   ["sklearn.preprocessing", "StandardScaler"],
   ["sklearn.tree", "DecisionTreeClassifier", {"max_depth": 5}]],
 ["sklearn.ensemble", "RandomForestClassifier", {"n_estimators": 100}],
 ["sklearn.ensemble", "ExtraTreesClassifier", {"n_estimators": 100, "class_weight": "balanced"}],
 ["sklearn.linear_model", "LogisticRegressionCV", {"solver": "liblinear", "l1_ratios": [1.0]}],
 ["sklearn.neural_network", "MLPClassifier", {"alpha": 1, "max_iter": 1000}],
 ["sklearn.svm", "SVC", {"probability": true},
  [{"kernel": ["rbf", "linear"], "C": [1, 10, 100, 1000]}]],
 ["sklearn.neighbors", "KNeighborsClassifier", {},
  [{"n_neighbors": [3, 5, 7, 9, 11, 13, 15, 17, 19],
    "weights": ["uniform", "distance"]}]]
 ],
 "permute": [true, false],
 "gen_feature_importance": false,
 "gen_permutation_importance": false,
 "permutation_importance_n_repeats": 5,
 "permutation_importance_scoring": "accuracy",
 "gen_shap": true,
 "nsamples": "auto",
 "l1_reg": "aic",
 "plot_top_n_shap": 16,
 "metrics": ["roc_auc_score", "f1_score", "precision_score", "recall_score"]
 }
```

## Output:
The workflow will output:
- `results-{timestamp}.pkl` containing 1 list per model used. For example, if the `pkl` file is
assigned to variable `results`, the models are accessed through `results[0]` to `results[N]`.
 If `permute: [false,true]` then it will output the model trained on the labels first (`results[0]`) and the model trained on the permuted labels second (`results[1]`). If there is an additional model, these will be accessed through `results[2]` (labels) and `results[3]` (permuted).

  Each model contains:
    - `dict` accessed through `results[0][0]` with model information:
        ```python
        import pickle as pk

        with open("results-20201208T010313.229190.pkl", "rb") as fp:
            results = pk.load(fp)

        print(results[0][0]) #1st model trained on labels
        ```

        `{'ml_wf.clf_info': ['sklearn.neural_network', 'MLPClassifier', {'alpha': 1, 'max_iter': 1000}], 'ml_wf.permute': False}`

        ```python
        print(results[3][0]) #2nd models trained on permuted labels
        ```

        `{'ml_wf.clf_info':['sklearn.linear_model', 'LogisticRegression', {'penalty': 'l2'}], 'ml_wf.permute': True}`

    - `pydra Result obj` accessed through `results[0][1].output`:
      which itself has attributes:
        - `feature_names`: from the columns of the data csv.

          ```python
          print(results[1][1].output.feature_names)
          ```

          `['mean radius', 'mean texture', 'mean perimeter', 'mean area', ... ]`

          And the following attributes organized in *n_splits* lists for *n_splits* train-test splits:
        - `output`: *n_splits* lists, each one with two lists for true and predicted labels.
        - `score`: *n_splits* lists each one containing M different metric scores.

          Three types of feature importance methods:

        - (1) `feature_importance`: standard feature importance method from *sklearn*. Limitation: not all models have standard methods and difficult to compare methods across models.
          - `pipeline.coef_` for linear models (coefficients of regression, SVC).
          - `pipeline.coefs_` for multi-layer perceptron, which returns `j` lists for `j` hidden nodes connections with each input
          - `pipeline.feature_importances_` for decision tree, Random Forest, or boosting algorithms

          ```python
          print(results[1][1].output.feature_importance)
          ```
        - (2) `permutation_importance`: the difference in performance from permutating the feature column as in [sklearn's permutation importance](https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html).
        Advantage: works for all models (i.e., model agnostic). Limitation: measures decrease in performance, not magnitude of each feature.

            ```python
              print(results[1][1].output.permutation_importance)
            ```

        - (3) `shaps`: `n_splits` lists each one with a list of shape (P,F) where P is the
        amount of predictions and F the different SHAP values for each feature.
        `shaps` is empty if `gen_shap` is set to `false` or if `permute` is set
        to true. Advantage: model agnostic, produces magnitude for each feature.

            ```python
              print(results[1][1].output.shaps)
            ```

        - `model`: A pickled version of the model trained on all the input data.
        One can use this model to test on new data that has the exact same input
        shape and features as the trained model. For example:

          ```python
          import pickle as pk
          import numpy as np

          with open("results-20201208T010313.229190.pkl", "rb") as fp:
              results = pk.load(fp)

          trained_model = results[0][1].output.model
          trained_model.predict(np.random.rand(1, 30))
          ```

          Please make sure the value of `results[N][0].get('ml_wf.permute')` is `False` to ensure that you are not using
          a permuted model.


- One figure per metric with performance distribution across splits (with or
without null distribution trained on permuted labels)
- `performance_table-{timestamp}` folder:
  - `test-performance-table_{metric}_all-splits_{timestamp).csv` with the test performance of each the model/s trained on each train-test split and median score
  - `test-performance-table_{metric}_with-95interval_{timestamp}.csv` with the median score and 95% interval across splits (not a true confidence interval, because the splits overlap) and median score of null model if available: `median score [95% interval; median null score]`
  - `test-performance-table_{metric}_corrected-ci_{timestamp}.csv` with the mean score and a 95% confidence interval that allows for the overlap between splits (Nadeau & Bengio, 2003). It describes the modeling procedure, not the final model.
- `stats-{metric}-{timestamp}.png`: one figure for each metric with the word `score` in its
  name. Annotations are p-values; color marks results below 0.05.
  - Off the diagonal, two models are compared with a two-sided corrected resampled t-test
    (Nadeau & Bengio, 2003) on their per-split score differences. A Holm correction covers
    all pairs. The test allows for the overlap between splits but is slightly liberal: in
    simulations with two equal models at the 0.05 level, it rejected in about 7% to 8% of runs
    with 100 rows and 6% with 200.
  - On the diagonal, each model is compared with chance by a permutation test, or by a
    corrected t-test against its null model if there are no permutations. See
    **Statistics**.
  - The numeric values are stored in a pickle with the same name.
- `shap-{timestamp}` dir
    - SHAP values are computed for each prediction in each split's test set
    (e.g., 30 train-test splits with 100 prediction will create (30,100) array).
     The mean is taken across predictions for each split (e.g., resulting in a
     (64,30) array for 64 features and 30 train-test splits).
    - For binary classification, a more accurate display of feature importance
    obtained by splitting predictions into TP, TN, FP, and FN, which in turn can
    allow for error auditing (i.e., what a model pays attention to when making
    incorrect/false predictions)
        - `quadrant_indexes.pkl`: The TP, TN, FP, FN indexes are saved in  as a
        `dict` with one `key` per model (permuted models without SHAP values will
        be skipped automatically), and each key `values` being a train-test split.
        - `summary_values_shap_{model_name}_{prediction_type}.csv` contains all
        SHAP values and summary statistics ranked by the mean SHAP value across
        train-test splits. A sample_n column can be empty or NaN if this split
        did not have the type of prediction in the filename (e.g., you may not
        have FNs or FPs in a given split with high performance).
        - `summary_shap_{model_name}_{plot_top_n_shap}.png` contains SHAP value
        summary statistics for all features (set to 1.0) or only the top N most
        important features for better visualization.

## Significance testing (experimental)

`pydra_ml.sharp_test` compares two models with the SHARP (Split-HAlf RePeated) test of
[Zeng et al. (2026)](https://doi.org/10.64898/2026.05.17.724301). Each repetition splits the
data into two halves and cross-validates both models within each half. The two halves share
no data, which allows the correlation between repetitions to be estimated rather than
assumed, as the corrected t-test does.

```python
from pydra_ml.sharp_test import sharp_compare

result = sharp_compare(
    X, y,
    clf_info_1=("sklearn.ensemble", "RandomForestClassifier", {"n_estimators": 100}),
    clf_info_2=("sklearn.linear_model", "LogisticRegression"),
    metric="roc_auc_score",
    groups=groups,  # optional: keeps the rows of a group together
    n_repeats=30,
    n_folds=5,
    experimental=True,
)
print(result.mean_diff, result.p_value, result.ci, result.rho)
```

Classifiers are stratified where possible. Metrics are computed as in the workflow. If you
already have score differences for the two halves, call `sharp_test` on its own.

It is experimental and is not part of the workflow, for these reasons:

- **Models train on less data.** With 5 folds, each model trains on 40% of the rows. The
  better model at that size may not be the better one with all the data.
- **It is conservative.** In simulations it never clearly exceeded 5% false positives, but it
  rarely detects a difference if the correlation between repetitions (`result.rho`) is
  small. A non-significant result is weak evidence. See the tables in
  `pydra_ml/sharp_test.py`.
- **The method is a preprint** that has not been peer reviewed. Results match the reference
  values that its authors publish with their package,
  [sharp-cv](https://github.com/TianCZeng/sharp-cv).

## Debugging

You will need to understand a bit of pydra to know how to debug this application for
now. If the process crashes, the easiest way to restart is to remove the `cache-wf`
folder first. However, if you are rerunning, you could also remove any `.lock` file in the `cache-wf` directory.


## Developer installation

Install repo in developer mode:

```
git clone https://github.com/nipype/pydra-ml.git
cd pydra-ml
uv pip install -e '.[dev]'
```

It is also useful to install pre-commit, which takes care of styling when
committing code. When pre-commit is used you may have to run git commit twice,
since pre-commit may make additional changes to your code for styling and will
not commit these changes by default:

```
pip install pre-commit
pre-commit install
```

### Project structure

- `tasks.py` contain the Python functions.
- `classifier.py` contains the Pydra workflow and the annotated tasks.
- `report.py` contains report generation code.
