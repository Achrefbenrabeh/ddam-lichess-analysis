# Lichess games analysis with PySpark

Group project for **Distributed Data Analysis and Mining (DDAM), 2026/27**.

We study one month of Lichess games (January 2024): how time limits relate to openings and results, when the lower-rated player wins, which openings beat their ratings, and whether games fall into distinct profiles.

## Questions

| # | Type | Question | Notebook |
|---|---|---|---|
| Q1 | Analytical | How do time limits relate to opening choice and results, at different skill levels? | `03_Q1_Time_Control_and_Openings.ipynb` |
| Q2 | Analytical | When does the lower-rated player beat the higher-rated player? | `04_Q2_When_Upsets_Happen.ipynb` |
| Q3 | Analytical | Which opening families do better than the ratings suggest? | `05_Q3_Openings_vs_Ratings.ipynb` |
| Q4 | Unsupervised | Do games fall into distinct profiles? | `06_Q4_Clustering.ipynb` |
| Q5 | Supervised | Can we predict an upset before the game starts? | `07_Q5_Upset_Prediction.ipynb` |

## Repository contents

| File | What it does |
|---|---|
| `01_Data_Understanding.ipynb` | Explores the raw CSV (schema, distributions, target). Changes nothing. |
| `02_Data_Cleaning.ipynb` | Quality checks, flags and one "usable" column per question; writes the clean table to `outputs/lichess/clean/v1` (Parquet). |
| `03`–`05` | The three analytical questions. |
| `06_Q4_Clustering.ipynb` | Clustering with K-means and bisecting K-means (Spark MLlib). |
| `07_Q5_Upset_Prediction.ipynb` | Upset prediction with logistic regression and random forest (Spark MLlib), compared with two baselines. |
| `common.py` | Shared code used by notebooks 03–07: starts Spark, reads the clean table, adds the shared columns. |
| `requirements.txt` | Python packages. |

## Setup

1. **Java 17 or newer** (PySpark 4 needs it). Check with `java -version`; set `JAVA_HOME` if several versions are installed.
2. **Python 3.10 or newer**, then the packages:
   ```bash
   pip install -r requirements.txt
   ```
3. **The data** (not in this repository, about 400 MB): download `games_metadata_profile_2024_01.csv` from the Kaggle dataset
   https://www.kaggle.com/datasets/shkarupylomaxim/chess-games-dataset-lichess-2017-may
   and put it in a folder called `data/` at the root of the repository:
   ```
   data/games_metadata_profile_2024_01.csv
   ```

## How to run

Start Jupyter **from the root of the repository** (the notebooks use relative paths and import `common.py` from there), choose the **Python 3** kernel, and run the notebooks in this order:

1. `01_Data_Understanding.ipynb`
2. `02_Data_Cleaning.ipynb`: creates `outputs/lichess/clean/v1`. Check the counts it prints: **130,922 games**, and for Q1/Q4 **121,335 usable** (97,202 train, 24,133 test).
3. `03`, `04`, `05`, `06`, `07` in any order: they only read the clean table.

Notebook 06 takes about 5–7 minutes on a laptop (2 cores, 4 GB for Spark) and notebook 07 about 10–15 minutes (cross-validation); the others take a few minutes each.

## Notes

- **Running 02 again:** notebook 02 refuses to overwrite an existing clean table (`errorifexists`). Delete `outputs/lichess/clean/v1` first, or change `OUTPUT_VERSION` in notebook 02 and `CLEAN_PATH` in `common.py`.
- **Windows without Hadoop:** Spark normally needs `winutils.exe` to write files on Windows. If it is missing, notebook 02 writes the same Parquet files with pyarrow instead, and the other notebooks read the files one by one. Nothing to install.
- **Train and test:** games are split 80/20 by a hash of the game link in notebooks 01–02. Results are studied on train only; the test games are kept for the learning tasks.
- **Reproducibility:** all random steps use fixed seeds. Spark's clustering and random forest can still differ slightly between machines (number of cores, how the Parquet files were written), so the numbers in the notebook text refer to one reference run.

## GenAI usage

Parts of this project were prepared with the help of an AI assistant (Claude); the details are declared in the report.
