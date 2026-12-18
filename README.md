# City Hotel Booking Demand: Regression, Classification and Clustering

 We predict two things about a hotel booking at the moment it is confirmed, and we segment the bookings we already hold:

- Regression: the average daily rate of a booking (`ADR`).
- Classification: whether the booking will be cancelled (`IsCanceled`).
- Clustering: customer segments built from booking-time features only.

The work runs as one pipeline: clean the data, build features, split, cap outliers, train and tune the models, compare them, fit the artifacts, score the locked test split once, and serve everything in a Streamlit app. Every number in the report comes from a file in `outputs/`.

Repository: https://github.com/Mohamedbassam25/Hotel-Booking-ML

## Repository layout

```
main.py                  command line entry point (see "Command line")
config.yaml              seed, folds, model lists, selection rules, every path
requirements.txt         pinned dependencies
data/H2.csv              raw dataset, committed
src/data/                load, inspect, clean, features, EDA
src/preprocessing/       split, outlier caps, shared preprocessor, leakage audit
src/regression/          ADR: baseline, tuning, plots, final fit
src/classification/      IsCanceled: baseline, tuning, plots, final fit
src/clustering/          K-Means, Ward and GMM searches, comparison, profile, cluster plot
src/features/            PCA and LDA: variance figure, comparison, saved artifacts
src/evaluation/          metrics, results recorder, comparison tables, final test, split gap
src/inference/           predict, fit_artifacts, cli
src/tuning/              shared randomized search engine
src/app/app.py           Streamlit application, nine pages
artifacts/               fitted models and metadata, committed
outputs/                 result tables, figures and tuning logs, committed
tests/                   pytest suite
```

Each `src` folder has a `NOTES.md` with the reasoning and the numbers for that part.

## Dataset

`data/H2.csv` is the city hotel part of the Hotel Booking Demand data: 79,330 bookings, 31 columns, arrivals between 1 July 2015 and 31 August 2017. The hotel is in Lisbon, Portugal. One row is one booking, and `IsCanceled` and `ADR` are the two targets.

Source: N. Antonio, A. Almeida and L. Nunes, "Hotel booking demand datasets", Data in Brief 22 (2019), 41-49, doi:10.1016/j.dib.2018.11.126. `H2.csv` is distributed as supplementary material with that article and is also mirrored on Kaggle as "Hotel booking demand". The file is committed here, so nothing has to be downloaded to run the project.

## Setup

Python 3.10 or newer is required: the pinned versions in `requirements.txt` do not install on 3.9 and older. The team ran Python 3.13.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Every command below runs from the repository root.

The committed `data/H2.csv`, `artifacts/` and `outputs/` mean the app, `python main.py predict` and the tests work right after the install. The derived files under `data/` (clean file, feature file, split files, outlier caps) are generated and not committed, so the full pipeline below has to run before anything is retrained or refitted.

## Reproduce the results, in order

31 commands, in this order. Data comes first, because every model script reads files that `src/data` and `src/preprocessing` write. The outlier caps come before any fit, because every model trains on the capped training file.

### 1. Data

```
python src/data/load_data.py
python src/data/inspect_data.py
python src/data/clean_data.py
python src/data/features.py
python src/preprocessing/split.py
python src/preprocessing/outliers.py
python src/data/eda.py
python src/preprocessing/audit.py
```

Writes `data/H2_clean.csv` (78,092 rows), `data/H2_features.csv` (51,066 rows, 28 columns, two of them targets), the stratified 80/20 split (40,852 training and 10,214 test rows), the six caps in `data/outlier_caps.json`, four EDA figures, and the leakage audit (five sections plus eight hard checks that must all pass).

Order inside this stage matters: `eda.py` reads the clean file, and `audit.py` reads the split files, so both run after the scripts above them.

### 2. Regression: ADR

```
python src/regression/baseline.py
python src/regression/tune.py
python src/regression/plots.py
```

Four models (LinearRegression, DecisionTreeRegressor, RandomForestRegressor, XGBRegressor), scored with chronological 5-fold cross-validation on booking date, training rows only. `tune.py` is the slow step: it samples 4 to 25 settings per model from the spaces at the top of that file. The selection rule sits in `config.yaml`: lowest tuned MAE, with a tie band that hands near-ties to RMSE and then to the deterministic model.

### 3. Classification: IsCanceled

```
python src/classification/baseline.py
python src/classification/tune.py
python src/classification/plots.py
```

Four models (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, XGBClassifier), same folds, F1 as the selection metric. `tune.py` also takes `--refit-only`, which reuses the saved search results instead of searching again.

### 4. Baseline versus tuned tables

```
python src/evaluation/compare_supervised.py
```

Reads `outputs/results_regression.csv` and `outputs/results_classification.csv` and writes the four `comparison_regression` and `comparison_classification` files.

### 5. Clustering

```
python src/clustering/baseline.py
python src/clustering/kmeans_sample_check.py
python src/clustering/hierarchical.py
python src/clustering/gmm.py
python src/clustering/artifacts.py
python src/clustering/compare.py
python src/evaluation/compare_clustering.py
python src/clustering/clusters_profile.py
python src/clustering/pca_clusters.py
```

`artifacts.py` fits and saves the deployed K-Means (k = 5) and has to run before the profile and the cluster plot, because both load `artifacts/kmeans.joblib`. The Ward and GMM searches and the K-Means sample check are scored on a common 5,000-row evaluation sample, which is why `kmeans_sample_check.py` exists.

### 6. PCA and LDA

```
python src/features/dimred.py
python src/features/dimred_compare.py
```

`dimred.py` writes the cumulative variance figure: 21 components keep 95.29% of the variance of the 58 preprocessed columns. `dimred_compare.py` compares original features, PCA and LDA with the tuned classifiers and writes `outputs/comparison_dimred.csv`. Neither reduction beat the original features, so neither is used by the deployed models.

### 7. Artifacts

```
python main.py fit-artifacts
```

Fits the selected models once and writes `artifacts/`. It runs `src/regression/train.py`, `src/classification/train.py`, `src/clustering/artifacts.py` and `src/features/dimred_artifacts.py`, then writes `artifacts/defaults.json` and `artifacts/metadata.json`. It needs `data/outlier_caps.json` and the tuned rows in `outputs/`, so stages 1 to 3 have to be done first.

### 8. Final test and split gap

```
python src/evaluation/final_test.py
python src/evaluation/split_gap.py
```

`final_test.py` scores the saved artifacts once on the locked test split and writes `outputs/final_test_results.csv`. It refuses to score again unless you pass `--new-artifacts`, which is only for a deliberate refit. `split_gap.py` explains the gap between cross-validation and test scores using the training split only, and writes `outputs/split_gap.csv`.

### 9. Tests

```
python -m pytest tests -q
```

22 tests: every app page opens, the inference helpers behave, the CLI lists its commands, the models fit and predict. The tests that need fitted models are skipped when `artifacts/` is empty.

### 10. Application

```
python main.py app
```

which runs `streamlit run src/app/app.py`. Nine pages: Overview, Dataset and EDA, Leakage audit, Model comparison, Tuning results, Score a booking, Customer segments, Selected models and test, Artifacts and commands. A page whose input file is missing names the command that creates it.

## Where results land

| Path | Written by | Holds |
| --- | --- | --- |
| `outputs/results_regression.csv` | `regression/baseline.py`, `regression/tune.py` | one row per model and stage, every metric ever recorded |
| `outputs/results_classification.csv` | `classification/baseline.py`, `classification/tune.py` | same schema as regression |
| `outputs/results_clustering.csv` | `clustering/compare.py` | six rows: baseline and tuned for each of the three algorithms |
| `outputs/comparison_regression.csv`, `.md` | `evaluation/compare_supervised.py` | baseline, tuned and delta per metric |
| `outputs/comparison_classification.csv`, `.md` | `evaluation/compare_supervised.py` | same |
| `outputs/comparison_clustering.csv`, `.md` | `evaluation/compare_clustering.py` | the six clustering rows with delta columns |
| `outputs/comparison_dimred.csv`, `.md` | `features/dimred_compare.py` | original features versus PCA versus LDA |
| `outputs/clustering_kmeans_search.csv`, `clustering_hierarchical_search.csv`, `clustering_gmm_search.csv`, `clustering_kmeans_sample_check.csv` | the four clustering search scripts | every k and setting that was tried, with silhouette and Davies-Bouldin |
| `outputs/tuning/<task>_<model>.json` | the two `tune.py` scripts | best score and best settings per model |
| `outputs/clusters_profile.csv` | `clustering/clusters_profile.py` | size, share and means per segment |
| `outputs/final_test_results.csv` | `evaluation/final_test.py` | one-time test scores, stamped with `artifacts_fitted_at` |
| `outputs/split_gap.csv` | `evaluation/split_gap.py` | chronological versus shuffled CV for both tasks |
| `outputs/figures/*.png` | `data/eda.py` (4), `regression/plots.py` (2), `classification/plots.py` (3), the clustering scripts (3), `features/dimred.py` (1) | 13 figures |

The earlier final test runs are kept as `final_test_results_previous_build.csv`, `_rf_build.csv` and `_mlp_build.csv`. They are never used to choose a model, a setting or a threshold.

## Saved artifacts and what reads them

| File | Contents | Read by |
| --- | --- | --- |
| `artifacts/regression.joblib` | the tuned ADR pipeline, preprocessor included | `src/inference/predict.py`, the app, `src/evaluation/final_test.py` |
| `artifacts/classification.joblib` | the tuned IsCanceled pipeline, preprocessor included | the same three |
| `artifacts/kmeans.joblib` | K-Means, k = 5, on the five booking-time clustering inputs | the same three |
| `artifacts/metadata.json` | training rows, input columns, outlier caps, ADR clip, cancel threshold, cross-validated scores, `fitted_at` | `predict.py`, the app, `final_test.py` |
| `artifacts/defaults.json` | one representative booking that prefills the form | the app |
| `artifacts/pca.joblib`, `artifacts/lda.joblib`, `artifacts/dimred_metadata.json` | PCA with 21 components and LDA with 1, and what they were fitted on | not used by the deployed models; listed on the app's artifacts page |

The model in each supervised artifact is the one `outputs/results_<task>.csv` selects, so the class name is read from there and from `artifacts/metadata.json` rather than from this file.

## Command line

`main.py` is a thin wrapper around `src/inference/cli.py`, so every command also runs as `python -m src.inference.cli ...`.

| Command | What it does |
| --- | --- |
| `python main.py analyze` | dataset summary after cleaning and feature engineering |
| `python main.py train --task data` | the seven data and preprocessing scripts |
| `python main.py train --task regression` | regression baseline, then the final fit |
| `python main.py train --task classification` | classification baseline, then the final fit |
| `python main.py train --task clustering` | the four searches, then comparison, profile and cluster plot |
| `python main.py train --task all` | the whole of the above plus `fit-artifacts`; it does not run the tuning |
| `python main.py tune --task regression` | the regression search |
| `python main.py tune --task classification` | the classification search |
| `python main.py tune --task clustering` | the four clustering search scripts |
| `python main.py compare --task all` | rebuilds the baseline versus tuned tables |
| `python main.py evaluate --task all` | prints the tables; fits nothing |
| `python main.py cluster` | the deployed segmentation, `--refresh` to rebuild it first |
| `python main.py predict --task all` | scores one booking: `--template` prints the JSON shape, `--input booking.json` reads a saved one, and the rest of the flags set fields such as `--lead-time`, `--adults`, `--market-segment`; `--task segment` also takes `--adr` |
| `python main.py fit-artifacts` | fits and saves everything in `artifacts/` |
| `python main.py audit` | the leakage audit and its hard checks |
| `python main.py final-test` | the one-time test result of the deployed artifacts |
| `python main.py app` | the Streamlit interface |

The figure scripts `src/regression/plots.py` and `src/classification/plots.py` are not part of any `main.py` subcommand. Run them directly, as in stages 2 and 3, after the tuning.

## Team

Listed in the order the pipeline runs.

| Member | Part | Git |
| --- | --- | --- |
| Mohamed Bassam | preprocessing, PCA/LDA, leakage audit, inference | `Mohamedbassam25` |
| Youssef Amr | regression | `Eng-Youssef-Amr-Abdelrahman` |
| Youssef Elnaggar | classification | `Yousef-Elnaggar` |
| Mohamed Fawzy | clustering, application | `hsjsbsbsbbsgg` <sub>Mohamed Fawzy user</sub> |
| Ziad | evaluation, tuning, CLI, final test | `Zeyad-Ibrahem` |

## Submission

Repository: https://github.com/Mohamedbassam25/Hotel-Booking-ML

Submitted commit: `<fill in after the last commit: git rev-parse --short HEAD>`
