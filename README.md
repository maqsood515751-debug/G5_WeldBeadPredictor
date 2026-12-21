# G5 Weld Bead Geometry Predictor (Machine Learning)

MME-429(L) Materials Engineering Lab-VI · Open-Ended Lab (Experiment 12) · Group 5

A web app that predicts GMAW bead **width, height and depth** (mm) from **wire feed speed** (m/min), **travel speed** (mm/s) and **voltage** (V), checks the model against welding physics, and recommends parameters for a target bead.

> **Website:** https://maqsood515751-debug.github.io/G5_WeldBeadPredictor/ · **App:** https://g5-weld-bead-predictor.streamlit.app · **GitHub:** https://github.com/maqsood515751-debug/G5_WeldBeadPredictor

## Project structure

```
G5_WeldBeadPredictor/
├── data/
│   ├── raw/                 original dataset files, never edited
│   ├── clean/               written only by the notebook
│   └── data_dictionary.md   every column: meaning, unit, type, source
├── notebooks/analysis.ipynb cleaning, exploration, training, evaluation
├── app/                     Streamlit app, trained models, upload template
├── results/figures/         plots produced by the notebook
├── site/                    Quarto website pages
├── requirements.txt
└── README.md
```

## How to reproduce

1. Put `aws_a5_1_all.csv` and `aws_a5_2_all.csv` (or the instructor's `G5_dataset.csv`) in `data/raw/`.
2. Install the libraries: `pip install -r requirements.txt jupyter`
3. Run the notebook: `jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb`
   (or double-click `run_analysis.bat` on Windows, or open it in Google Colab).

## Method in brief

- Models: Linear Regression and Random Forest (300 trees), one per output.
- Evaluation: **experiment split** (train on experiment 1 → test on 2, then swap) and **blocked split** (5 contiguous time blocks). A random split is run for comparison only, because rows recorded close together in time are nearly identical and a random split overestimates R².
- Metrics: R² and MAE (mm). Physics checks: width, height and depth should increase with wire feed speed and decrease with travel speed.

## Data source and licence

R. Thompson Martinez, G. Alvarez Bestard and S. C. Absi Alfaro, "Two gas metal arc welding process dataset of arc parameters and input parameters," *Data in Brief*, 35, 106790, 2021. Data: https://doi.org/10.17632/2nyjpb89bf.1 (CC BY 4.0). Only this dataset is used.

## Publishing (for the team)

1. **GitHub**: create a public repository named `G5_WeldBeadPredictor` and push this folder (see `HOW_TO_FINISH.md` in the submission folder). Each team member should commit their own part.
2. **Website**: in the repository, open *Settings → Pages* and choose *Deploy from a branch*, branch `main`, folder `/docs`. To rebuild the site after a change, run `quarto render` inside `site/`.
3. **App**: on [share.streamlit.io](https://share.streamlit.io), click *Create app*, choose the repository, branch `main` and main file `app/app.py`. Under *Advanced settings*, pick Python 3.12.
4. Put the three links at the top of this README, in `site/index.qmd` and `site/app.qmd` (replace `APP_URL` and `GITHUB_URL`), and in `2_URL.txt`.
