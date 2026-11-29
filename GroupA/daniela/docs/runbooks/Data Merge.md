# Data Merge

`src/merge.py` merges the three cleaned CSVs into one table per subject. It
replaces the old `data_merge.py`.

## Usage

Run from `GroupA/daniela`:

```shell
# Automatically shifted data
python -m src.merge --source clean_data_auto

# Manually repaired data
python -m src.merge --source clean_data_manual

# Keep subjects that are missing from one source
python -m src.merge --source clean_data_auto --how outer
```

From the repository root:

```shell
python GroupA/daniela/src/merge.py --source clean_data_auto
```

## Arguments

| Argument | Choices | Default | Description |
|---|---|---|---|
| `--source` | `clean_data_auto`, `clean_data_manual` (any directory under `data/` with the three cleaned files) | required | Cleaned-data directory to read from and write to |
| `--how` | `inner`, `outer` | `inner` | `inner`: subjects present in all three files; `outer`: union, missing cells left empty |
| `--folder` | path | repository root | Project root containing `data/` |

## Inputs

Read from `data/<source>/`:

| File | Description |
|---|---|
| `Résultats_WPPSI_III.csv` | WPPSI results (2 header rows) |
| `HRV_Lineaire_Full.csv` | Linear HRV (1 header row + 1 coding row) |
| `HRV_NonLineaire_Full.csv` | Non-linear HRV (1 header row + 1 coding row) |

Run [Preprocessing](Preprocessing.md) first.

## Merge key

Rows are matched on the subject **NUMBER**, stored as `Numéro`. Initials are
kept for reference but are never used for matching: the same initials occur for
different children.

## Column naming

Non-key columns receive a source suffix:

- `_WPPSI` — WPPSI columns
- `_Linear` — linear HRV columns
- `_NonLinear` — non-linear HRV columns

The merge key `Numéro` is not suffixed. This prevents collisions such as
`Monogramme`, `DDN`, `Date` or `Recorder` across sources.

### WPPSI two-row header

The WPPSI export has two header rows:

1. group labels, written only in the first cell of each merged block:
   `NS Verb.`, `NS Perf.`, `Note composite`, `Rang percentile`,
   `Intervalle de confiance (95%)`;
2. the real variable names: `QIV`, `QIP`, `QIT`, `NCL`, `COM`, `CUB`, ...

`src/merge.py` forward-fills the group labels and combines both rows, so the
WPPSI columns become unambiguous, for example:

| Combined name | Meaning |
|---|---|
| `Note composite QIT_WPPSI` | Full-scale IQ (FSIQ / QIT) |
| `Note composite QIV_WPPSI` | Verbal IQ (QIV) |
| `Note composite QIP_WPPSI` | Performance IQ (QIP) |
| `Rang percentile QIT_WPPSI` | FSIQ percentile rank |
| `NS Verb. COM_WPPSI` | Comprehension subtest |
| `NS Perf. CUB_WPPSI` | Cubes subtest |

**Do not use the old group-only names.** Before the 2026-11-29 correction, only
the first header row was used, so `Note composite_WPPSI` silently selected QIV
(verbal IQ), not QIT. The old runs `run_001_*` and `run_002_*` are kept as
legacy; `run_003_*` and `run_004_*` use the corrected names.

## Output

```text
data/<source>/merged_dataset.csv
```

Tab-separated, UTF-8, one header row followed by one row per subject. The file
is gitignored.

The script prints the number of subjects, the number of columns and the output
path.

## Consistency checks

After the merge, the date-of-birth columns are compared:

- `DDN_WPPSI` — WPPSI DOB (combined from the two-row WPPSI header)
- `DDN_Linear`
- `DDN_NonLinear`

The old positional name `Col2_WPPSI` is still accepted as a fallback for merged
files produced before the header fix.

If the dates differ for a subject, the mismatch is reported. A missing DOB
column is reported as a skipped check, not treated as an error.

## Related

- [Preprocessing](Preprocessing.md)
- [Feature Cleaning](Feature%20Cleaning.md)
- [Experiment Tracking](Experiment%20Tracking.md)
