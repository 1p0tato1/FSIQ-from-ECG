# GroupA/daniela — FSIQ from neonatal HRV

Reproducible experiment workspace for predicting WPPSI-III IQ scores from
neonatal linear and non-linear HRV features (AuBE cohort, `Passage == "M0"`).

## Layout

```text
GroupA/daniela/
├── src/                     # all pipeline code
│   ├── preprocessing.py     # clean raw WPPSI + HRV files
│   ├── merge.py             # merge the three cleaned sources
│   ├── features.py          # numeric cleaning, leakage guard
│   ├── feature_selection.py # filter + embedded + SHAP selection inside CV
│   ├── train.py             # nested CV, metrics, models, plots
│   ├── models.py            # load fitted models / target pipelines
│   ├── summarize.py         # results/SUMMARY.md
│   └── config.py            # shared config/path helpers
├── experiments/
│   ├── config.yaml
│   └── runs/<run_id>/       # metrics.json, params.json, predictions.csv, ...
├── notebooks/               # exploration only
├── docs/
│   ├── runbooks/
│   └── reports/Antwort/     # German theory / math documents
├── results/SUMMARY.md
└── ../../data/              # raw + derived data (local only, gitignored)
```

## Quick start

From `GroupA/daniela`:

```shell
# Auto shift experiment
python -m src.preprocessing --shift-repair auto
python -m src.merge --source clean_data_auto
python -m src.features --source clean_data_auto
python -m src.train --config experiments/config.yaml --run-id run_003_auto_shift_qit

# Manual shift experiment (hand-repaired files live in data/clean_data_manual/)
python -m src.preprocessing --shift-repair manual
python -m src.merge --source clean_data_manual
python -m src.features --source clean_data_manual
python -m src.train --config experiments/config.yaml --run-id run_004_manual_shift_qit

# Aggregate
python -m src.summarize
```

The scripts also work from the repository root:

```shell
python GroupA/daniela/src/preprocessing.py --shift-repair auto
```

## Targets

The WPPSI file has two header rows: group labels first (`Note composite`,
`Rang percentile`, ...) and the real variable names second (`QIV`, `QIP`, `QIT`,
`NCL`, ...). The merge now combines both rows, so the target names are
unambiguous:

| Target column | WPPSI variable | Meaning |
|---|---|---|
| `Note composite QIT_WPPSI` | QIT | Full-scale IQ (FSIQ) — primary target |
| `Note composite QIV_WPPSI` | QIV | Verbal IQ |
| `Note composite QIP_WPPSI` | QIP | Performance IQ |
| `Rang percentile QIT_WPPSI` | QIT percentile | FSIQ percentile rank |

> **Correction (2026-11-29).** The previous target names were taken from the
> first (group-label) header row only. `Note composite_WPPSI` was therefore
> **QIV (verbal IQ)**, not QIT; `NS Verb._WPPSI` was the COM subtest and
> `NS Perf._WPPSI` the CUB subtest. Runs `run_001_*` / `run_002_*` are kept as
> legacy; the corrected runs are `run_003_auto_shift_qit` and
> `run_004_manual_shift_qit`. Details: `docs/runbooks/Data Merge.md` and
> `personal-work/2026-11-29_Correccion_targets_WPPSI_v1.md`.

## Models

Ridge, Lasso, ElasticNet, BayesianRidge, RandomForest, LightGBM, XGBoost and SVR.
Each is tuned with nested CV (outer 5-fold, inner 4-fold GridSearchCV). Imputation,
scaling and the three-step feature selection (univariate filter, Lasso, SHAP) are
fitted inside each training fold. The best model per target is selected by
outer-CV MAE.

Note: `src/features.py` also removes constant and `|corr| > 0.95` features once,
before the CV, as an unsupervised pre-filter. It uses no target values, but it is
not fitted fold-by-fold; do not describe the whole preprocessing chain as
"leakage-free".

## Results

Corrected runs (`run_003_auto_shift_qit`, `run_004_manual_shift_qit`). MAE is
the mean outer-fold MAE of the best model; the baseline is the MAE of predicting
the training-fold mean.

| Run | Target | Best model | MAE | R² | Mean baseline MAE |
|---|---|---|---:|---:|---:|
| `run_004_manual_shift_qit` | `Note composite QIT_WPPSI` (FSIQ) | BayesianRidge | 10.45 | −0.026 | 10.47 |
| `run_004_manual_shift_qit` | `Note composite QIV_WPPSI` (VIQ) | SVR | 11.63 | +0.001 | 11.60 |
| `run_004_manual_shift_qit` | `Note composite QIP_WPPSI` (PIQ) | SVR | 9.92 | −0.004 | 9.88 |
| `run_004_manual_shift_qit` | `Rang percentile QIT_WPPSI` | Ridge | 22.66 | +0.002 | 22.92 |
| `run_003_auto_shift_qit` | `Note composite QIT_WPPSI` (FSIQ) | Lasso | 10.54 | −0.017 | 10.47 |
| `run_003_auto_shift_qit` | `Note composite QIV_WPPSI` (VIQ) | Lasso | 11.73 | −0.028 | 11.56 |
| `run_003_auto_shift_qit` | `Note composite QIP_WPPSI` (PIQ) | SVR | 10.05 | −0.013 | 9.93 |
| `run_003_auto_shift_qit` | `Rang percentile QIT_WPPSI` | BayesianRidge | 22.66 | −0.007 | 22.90 |

All models are close to or worse than the mean predictor (R² around zero or
negative). That is the known weak-signal result for this cohort, not a pipeline
failure. The old headline MAE 11.63 is reproduced exactly by the **QIV** target,
which confirms the relabeling; the corrected **FSIQ** MAE is 10.45, essentially
the mean baseline.

See `results/SUMMARY.md` for all models and
`docs/reports/archive/legacy_results/` for the old (optimistic) tables.

## Data warning

Raw files (`Résultats_WPPSI_III.csv`, `HRV_Lineaire_Full.csv`,
`HRV_NonLineaire_Full.csv`) contain children's health data. They stay local and
are never committed. All derived CSVs, models and plots are gitignored.

## Documentation

- [Preprocessing](docs/runbooks/Preprocessing.md)
- [Data Merge](docs/runbooks/Data%20Merge.md)
- [Feature Cleaning](docs/runbooks/Feature%20Cleaning.md)
- [Training](docs/runbooks/Training.md)
- [Experiment Tracking](docs/runbooks/Experiment%20Tracking.md)
- [Important milestones](docs/runbooks/Important%20milestones.md)
