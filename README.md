# Titanic Survival Prediction

A beginner machine learning project that predicts whether a Titanic passenger survived, built in Google Colab using seaborn's built-in `titanic` dataset.

## What's inside
- Data exploration (`head`, `shape`, `info`, `describe`)
- Cleaning: dropped leaky and duplicate columns, filled missing values
- Encoding text columns with `get_dummies`
- Train/test split (80/20, stratified)
- Models: DummyClassifier (baseline), LogisticRegression, RandomForest
- A Pipeline with `SimpleImputer` to prevent data leakage
- Three seaborn charts (survival by sex, class, and age)

## Results
| Model | Test accuracy |
|---|---|
| Baseline (everyone died) | ~0.61 |
| Logistic Regression | ~0.80 |
| Random Forest | ~0.80 |

(Replace with your own numbers.)

## Key lessons
- Always compare against a baseline.
- Test on data the model never saw.
- Watch for data leakage, such as the `alive` column.

## Tools
Python, pandas, seaborn, matplotlib, scikit-learn

## How to run
Open `titanic_survival.ipynb` in Google Colab and choose **Runtime → Run all**. No downloads needed.
