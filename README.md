# Predicting Diabetes with Ensemble Methods
CS 439 Introduction to Data Science, Fall 2026 · **Group 70**: Laksh Trivedi, Ethan Rubinstein

We predict whether a person has diabetes (or prediabetes) from 21 health-survey answers, and compare a single Decision Tree with ensemble methods (Random Forest, AdaBoost, Gradient Boosting) plus a Logistic Regression baseline.

## Data
`diabetes_binary_health_indicators_BRFSS2015.csv`: the CDC Diabetes Health Indicators dataset (BRFSS 2015), 253,680 rows and 21 features ([Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset), [UCI #891](https://archive.ics.uci.edu/dataset/891)). About 22 MB, included in the repo.

## Files
| File | What it is |
|---|---|
| `CS439_Stage2_Group70.ipynb` | Main analysis: cleaning, statistics, z-score outliers, PCA, K-Means, 5 models, cross-validation, results |
| `app.py` | Streamlit dashboard: sidebar (model, number of trees, max depth, scatter features) and tabs Data Overview, Model Comparison, Model Details, Try a Prediction |
| `requirements.txt` | Python packages needed |
| `figures/` | Charts used in the slides |
| `slides/` | Stage 1 and Stage 2 presentations |
| `docs/` | Stage 2 presentation split and speaker cheat sheets |

## Setup (once)
Needs Python 3.10+ and scikit-learn 1.4 or newer. A virtual environment keeps the packages inside the project:

**Windows (PowerShell)**
```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run
- **Notebook:** open `CS439_Stage2_Group70.ipynb` in Jupyter / VS Code / PyCharm (pick the `.venv` interpreter) and run all cells. Cross-validation takes about 2 minutes.
- **Dashboard:** `.\.venv\Scripts\python.exe -m streamlit run app.py` on Windows, or `.venv/bin/python -m streamlit run app.py` on macOS. It opens at http://localhost:8501. The **first** run trains the 5 models (about 30 seconds) and saves them in `saved_models/`; after that the app starts in about 2 seconds. A new slider setting trains that model once and saves it too. `saved_models/` is not in Git, so each person's first run builds their own copy. Delete the folder if you change the data or the model code.

## Stage 2 results
| Model | ROC-AUC (5-fold cross-validation) | Recall on the test set (45,895 people) |
|---|---|---|
| Logistic Regression | 0.807 | 76.0% |
| Decision Tree | 0.802 | 77.7% |
| Random Forest | 0.813 | 77.7% |
| AdaBoost | 0.811 | 76.7% |
| **Gradient Boosting** | **0.816** | **79.8%** |

Always predicting "no diabetes" gives 84.7% accuracy but 0% recall, so we compare models on recall and ROC-AUC.

## Team
- **Laksh Trivedi**: dataset, statistics and exploration
- **Ethan Rubinstein**: models, evaluation and dashboard

Both: slides and reports. To contribute, run `git pull` before you start and push small, clearly described commits. Avoid editing the notebook at the same time, since notebooks are hard to merge.
