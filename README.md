# Predicting Diabetes with Ensemble Methods
CS 439 Introduction to Data Science, Fall 2026 · **Group 70**: Ethan Rubinstein, Laksh Trivedi

We predict whether a U.S. adult has been told by a doctor that they have diabetes, using 17 answers from two CDC health surveys (**1,035,367 people**). We compare five models (Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting), test whether **combining** them (soft voting, stacking with Logistic Regression or Naive Bayes) does better, and look at how diabetes changed **by year**.

## Final results (test set, 207,074 people)
| Model | ROC-AUC | Recall |
|---|---|---|
| **Gradient Boosting** | **0.845** | **81.5%** |
| Stacking (Logistic Regression) | 0.844 | 80.6% |
| Soft voting (average of 5) | 0.842 | 79.9% |
| Stacking (Naive Bayes) | 0.842 | 81.3% |
| Random Forest | 0.840 | 80.4% |
| AdaBoost | 0.837 | 78.2% |
| Decision Tree | 0.835 | 79.9% |
| Logistic Regression | 0.833 | 77.2% |

Combining does not beat Gradient Boosting: the five models give the same answer for 87.6% of people. Diagnosed diabetes rose from 9.4% to 10.0% of U.S. adults between 2019 and 2024 (NHIS), within every age band. See the report for all takeaways.

## Data
| File | What it is |
|---|---|
| `data/pooled_2019_2024.csv.gz` | 1,035,367 adults: BRFSS 2021 & 2023 and NHIS 2019–2024, the 17 questions both surveys share, plus survey weights (10 MB) |
| `data/brfss_kaggle_style_2021_2023.csv.gz` | BRFSS 2021 & 2023 in the Stage 2 (Kaggle) coding, for the year-to-year test |
| `diabetes_binary_health_indicators_BRFSS2015.csv` | Stage 2 data: BRFSS 2015, Kaggle "Diabetes Health Indicators" |

Sources: [CDC BRFSS annual survey data](https://www.cdc.gov/brfss/annual_data/annual_data.htm) and NHIS, cleaned into one format by [HCDD v0.2.1](https://zenodo.org/records/24367890) (CC BY 4.0). `prepare_data.py` rebuilds the two `data/` files from the HCDD downloads (put them in `data/raw/`); you don't need to run it.

## Files
| File | What it is |
|---|---|
| `CS439_Final_Group70.ipynb` | **Final analysis**: data, statistics, PCA/k-means, diabetes by year, 5 models, 5-fold CV, combining models, cutoff, older-year test, feature importance, subgroups, takeaways |
| `app.py` | Streamlit dashboard: model / trees / depth / **cutoff** / **survey & year** controls; tabs Data Overview, **Years**, Model Comparison (incl. soft voting and stacking), Model Details, Try a Prediction |
| `report/` | Final report (IEEE conference format, `report.pdf`), one-page summary (`summary.pdf` / `summary.docx`, in the course sample format) and the report LaTeX source |
| `slides/` | Stage 1, Stage 2 and final presentations |
| `results/` | Result tables written by the notebook (the dashboard reads some of them) |
| `figures/` | Charts (`final_*.png` are from the final notebook) |
| `docs/` | Stage 2 cheat sheets and the demo video script |
| `video/` | Demo video (`CS439_Group70_Demo.mp4`, 3:57) |
| `CS439_Stage2_Group70.ipynb` | Stage 2 notebook (BRFSS 2015 only), kept for reference |
| `notebook_src.py` | Plain-Python source of the final notebook |

## Setup (once)
Needs Python 3.10+ and scikit-learn 1.4 or newer.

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
- **Notebook:** open `CS439_Final_Group70.ipynb` in Jupyter / VS Code (pick the `.venv` interpreter). It is saved with all outputs; running every cell again takes about 20 minutes, mostly the 5-fold stacking step.
- **Dashboard:** `.\.venv\Scripts\python.exe -m streamlit run app.py` (Windows) or `.venv/bin/python -m streamlit run app.py` (macOS/Linux). It opens at http://localhost:8501. The **first** run trains the 5 models on 828,293 people (a few minutes, AdaBoost is the slow one) and saves them in `saved_models/`; after that it starts in seconds. The cutoff slider and the filters never retrain anything.

## Team
- **Ethan Rubinstein** (project lead): data pipeline, models, combining experiments, dashboard, report
- **Laksh Trivedi**: data statistics and exploration, presentations
