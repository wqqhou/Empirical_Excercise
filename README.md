# ED Census and Length of Stay

This folder contains the code, results, and memo for the ED census exercise.
Run the commands below from the project root, which contains `encounters.csv`,
`physician_shifts.csv`, and `scripts/`.

## Setup

Tested with Python 3.11.1, NumPy 2.4.6, pandas 3.0.3, and matplotlib 3.10.9.
To create an environment with these package versions on macOS/Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.6 pandas==3.0.3 matplotlib==3.10.9
```

## Reproduce the results

Run these scripts in order, using their default options:

```sh
python scripts/validation.py
python scripts/manipulation.py
python scripts/regression.py
python scripts/composition_analysis.py
```

| Script | Purpose |
|---|---|
| `validation.py` | Check data quality and remove encounters with inconsistent event ordering. |
| `manipulation.py` | Calculate durations, department/physician census, and elapsed shift time; generate mean and percentile charts. |
| `regression.py` | Fit five nested models with physician/week clustered SEs, then refit M4/M5 strictly after shift start. |
| `composition_analysis.py` | Create the three-panel descriptive comparison of pre-shift and on-shift assignments. |

`regression.py` imports `inference_utils.py` automatically. The composition script
uses the original common-sample IDs saved by the regression script.

## Outputs and checks

- `data/interim/`: cleaned encounters, calculated features, and chart-summary CSVs.
- `figures/`: all analysis figures as PNG and PDF.
- `results/regressions/`: model summaries, all coefficients and clustered inference,
  sample IDs, and a text report. Restricted M4/M5 results are in `after_shift_start/`.

Expected sample sizes are **410,571 cleaned encounters**, **393,042 common
regression observations**, and **307,424 strictly-after-start observations**.
Default assigned-census charts and regressions retain census bins with at least
500 encounters. The composition figure uses five-patient bins and requires at
least 30 observations per group for standardization. It defines on-shift as
elapsed time **≥0**, while the restricted regressions require **>0**.

## Build the memo (optional)

After generating the results, use a LaTeX installation with `latexmk`:

```sh
latexmk -pdf memo.tex
```

Keep the supplied `reference/` files, which the memo also uses. This rebuilds
`memo.pdf`; numerical values written in the memo text/table are maintained manually.

See [data and method notes](docs/data_and_methods.md) for variable definitions,
census conventions, sample rules, and inference details.
