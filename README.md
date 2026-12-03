# UFC Fight Outcome Prediction

University project predicting UFC fight outcomes from historical bout data (8,400 fights and 2,610 fighters, 1994-2025).

Live demo: https://megarom02.github.io/ufc-fight-prediction/

## Results

We evaluated several scikit-learn models across 5 chronological time-series folds, using pre-fight career stats, Elo ratings, and fighter-swap augmentation so the model doesn't overfit to who is listed as Fighter A.

- **Best overall:** Logistic Regression (`0.6073` ROC-AUC, `57.43%` accuracy)
- **Most recent window (2021-2023):** HistGradientBoosting hit `0.6343` ROC-AUC and the soft-voting ensemble reached `60.69%` accuracy

![Model Comparison](assets/model_comparison.png)

![Performance Across Folds](assets/fold_stability.png)

![Top 15 Features](assets/feature_importance.png)

## How to Run

Install locally:

```bash
git clone https://github.com/megarom02/ufc-fight-prediction.git
cd ufc-fight-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Predict a matchup from the CLI:

```bash
ufc-predict --matchup "Islam Makhachev" "Ilia Topuria" --title-bout
```

Run the 5-fold benchmark (and optionally regenerate charts / web model files):

```bash
ufc-predict
ufc-predict --generate-plots --export-web docs/data
```

Run the web app locally or run the tests:

```bash
python3 -m http.server 8000 -d docs
pytest -v
```

## Limitations

The dataset only has fight stats and records, not physical attributes (height, reach, age, stance) or betting odds, which limits how high accuracy can get. Adding those or updating the dataset with newer events would be the main next steps.

## Authors

- Subhi Alloush (`suao23@student.bth.se`)
- Omar Idris (`omid23@student.bth.se`)
