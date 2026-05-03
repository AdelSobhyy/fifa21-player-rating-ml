# FIFA 21 Player Rating ML Project

This project cleans and explores the messy FIFA 21 player dataset, then trains regression and classification models with scikit-learn. It also includes a Streamlit dashboard for presenting the analysis interactively.

## Preview

![Streamlit dashboard overview](docs/screenshots/streamlit-dashboard.png)

![Model evaluation preview](docs/screenshots/model-results.png)

## Project Structure

```text
.
|-- app.py
|-- main.py
|-- data/
|   |-- raw/                 # Optional local raw dataset files
|   `-- processed/           # Generated cleaned datasets
|-- notebooks/
|   `-- fifa21_analysis.ipynb
|-- outputs/                 # Generated model metrics/plots
|-- docs/
|   `-- screenshots/         # README preview images
|-- reports/
|   `-- fifa21_ml_report.pdf
|-- src/
|   `-- fifa21_ml/
|       |-- data.py
|       |-- features.py
|       `-- modeling.py
|-- tests/
|   `-- test_features.py
|-- scripts/
|   `-- create_readme_screenshots.py
|-- pyproject.toml
|-- requirements.txt
`-- .gitignore
```

## Dataset

The project uses this Kaggle dataset:

[FIFA 21 Messy Raw Dataset for Cleaning/Exploring](https://www.kaggle.com/datasets/yagunnersya/fifa-21-messy-raw-dataset-for-cleaning-exploring)

Kaggle dataset slug:

`yagunnersya/fifa-21-messy-raw-dataset-for-cleaning-exploring`

The dataset is not committed to the repository. The script downloads it with `kagglehub`, or you can place `fifa21_raw_data.csv` in `data/raw/` and run with `--data-path`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run The Pipeline

Download the dataset automatically:

```bash
python main.py
```

Use a local CSV:

```bash
python main.py --data-path data/raw/fifa21_raw_data.csv
```

Save the cleaned dataset:

```bash
python main.py --save-cleaned data/processed/fifa21_cleaned.csv
```

## Streamlit App

Run the interactive dashboard:

```bash
streamlit run app.py
```

The app loads the same Kaggle dataset, runs the shared cleaning pipeline, shows the main EDA charts, and displays model evaluation tables.

## Tests

```bash
python -m unittest discover -s tests -v
```

## What The Pipeline Does

- Cleans column names and known encoding artifacts.
- Converts player value and wage fields into numeric values.
- Handles missing values in key modeling fields.
- Removes duplicate rows and extreme outliers in `Overall`.
- Trains regression models to predict player `Overall`.
- Trains classification models to predict preferred foot.

## Notes

The notebook is kept for exploratory analysis, while `main.py`, `app.py`, and `src/` contain the reproducible project pipeline for GitHub.
