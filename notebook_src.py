# %% [markdown]
# # CS 439 Final Project, Group 70: Predicting Diabetes with Ensemble Methods
# **Ethan Rubinstein and Laksh Trivedi**
#
# **Question:** using answers people give in a national health survey, can we predict who has been told they have diabetes, and does combining models do better than the best single model?
#
# **What changed since Stage 2** (from the professor's feedback):
# 1. **More people:** 1,035,367 adults from two CDC surveys (BRFSS 2021 and 2023, NHIS 2019 to 2024) instead of 229,474.
# 2. **Combining models:** soft voting, and stacking with Logistic Regression and with Naive Bayes on the five models' predicted risks.
# 3. **Years:** how the diabetes rate changed by year, and whether a model trained on an older year still works on a newer one.
# 4. **More takeaways** (end of the notebook).
#
# **Data sources.** BRFSS annual survey data (CDC, https://www.cdc.gov/brfss/annual_data/annual_data.htm) and NHIS, as cleaned and harmonized by HCDD v0.2.1 (Zenodo, record 24367890, CC BY 4.0). The 2015 file is the Kaggle "Diabetes Health Indicators" file from Stage 2. `prepare_data.py` builds the two files in `data/` from the HCDD downloads.
#
# Running the whole notebook takes about 15 to 20 minutes, mostly the 5-fold stacking step (section 7).

# %%
import time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (roc_auc_score, recall_score, precision_score, f1_score,
                             accuracy_score, confusion_matrix, roc_curve)
import os
warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GRAY = "#1f5f8b", "#e07a2f", "#9aa5b1"

# %% [markdown]
# ## 1. Load the data
# Each row is one adult who answered the survey. `Diabetes` = 1 if a doctor ever told them they have diabetes (pregnancy-only diabetes and prediabetes count as 0). `Weight` is the survey weight: how many US adults that person stands for. We use it only for the national rates in section 4.

# %%
df = pd.read_csv("data/pooled_2019_2024.csv.gz")
FEATURES = ["Age", "Sex", "Race", "Education", "Smoker", "GenHlth", "Insurance", "UsualCare", "BMI",
            "BPMeds", "CholMeds", "HeartDisease", "Stroke", "HighBP", "HighChol", "Depression", "PhysActivity"]
print(f"People: {len(df):,}   Features: {len(FEATURES)}")
print(df.groupby(["Survey", "Year"]).size().rename("people").to_string())

# %% [markdown]
# ## 2. Cleaning and basic statistics
# The HCDD build already turned "refused" / "don't know" answers into missing values. We dropped people with no diabetes answer or no age. A few questions are not asked every year (for example, NHIS asks about exercise only in even years), so some cells are still missing. Models fill those with the most common answer and get an extra yes/no column saying "this was missing".
#
# We do **not** drop duplicates here (unlike Stage 2): with 17 mostly yes/no questions, two different people often give identical answers, and the Stage 2 file had no respondent id to tell them apart. HCDD has a unique `record_id` for every person, so every row is a real person.

# %%
miss = (df[FEATURES].isna().mean() * 100).round(1).sort_values(ascending=False)
print("Percent missing per feature:\n" + miss[miss > 0].to_string())
print(f"\nDiabetic: {df.Diabetes.mean():.1%} of people (raw count, not weighted)")
print(df[["Age", "BMI", "GenHlth"]].describe().round(2).to_string())

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
r = df.groupby("Age").Diabetes.mean() * 100
ax[0].bar(r.index, r.values, color=BLUE); ax[0].set_title("Diabetes rate by age group"); ax[0].set_xlabel("Age group (1 = 18-24 ... 13 = 80+)"); ax[0].set_ylabel("% diabetic")
r = df.groupby("GenHlth").Diabetes.mean() * 100
ax[1].bar(r.index, r.values, color=BLUE); ax[1].set_title("By general health"); ax[1].set_xlabel("1 = excellent ... 5 = poor")
b = pd.cut(df.BMI, [0, 18.5, 25, 30, 35, 40, 100], labels=["<18.5", "18.5-25", "25-30", "30-35", "35-40", "40+"])
r = df.groupby(b, observed=True).Diabetes.mean() * 100
ax[2].bar(r.index.astype(str), r.values, color=BLUE); ax[2].set_title("By BMI"); ax[2].set_xlabel("BMI")
plt.tight_layout(); plt.savefig("figures/final_rates_by_group.png", bbox_inches="tight"); plt.show()

# %%
corr = df[FEATURES + ["Diabetes"]].corr()["Diabetes"].drop("Diabetes").sort_values()
plt.figure(figsize=(6, 5)); plt.barh(corr.index, corr.values, color=[ORANGE if v > 0 else GRAY for v in corr.values])
plt.title("Correlation of each feature with Diabetes"); plt.tight_layout()
plt.savefig("figures/final_correlation.png", bbox_inches="tight"); plt.show()
print(corr.sort_values(ascending=False).round(3).head(6).to_string())

# %% [markdown]
# ## 3. Exploration: z-scores, PCA and k-means (on a 50,000-person sample)
# Same steps as Stage 2: standardize (z-scores), squeeze the 17 features into 2 with PCA to draw them, and let k-means find 2 groups without seeing the answer.

# %%
s = df.sample(50_000, random_state=42)
Z = StandardScaler().fit_transform(SimpleImputer(strategy="most_frequent").fit_transform(s[FEATURES]))
pca = PCA(2, random_state=42).fit(Z); P = pca.transform(Z)
km = KMeans(2, n_init=10, random_state=42).fit(Z)
print(f"PCA keeps {pca.explained_variance_ratio_.sum():.0%} of the variation in 2 dimensions")
for c in range(2):
    m = km.labels_ == c
    print(f"Cluster {c}: {m.sum():,} people, {s.Diabetes.values[m].mean():.0%} diabetic")
zb = (df.BMI - df.BMI.mean()) / df.BMI.std()
print(f"BMI outliers (|z| > 3, BMI above {df.BMI.mean() + 3 * df.BMI.std():.0f}): {(zb.abs() > 3).sum():,} people, {df.Diabetes[zb.abs() > 3].mean():.0%} diabetic. Kept: they are real people.")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(P[:, 0], P[:, 1], c=s.Diabetes, s=2, cmap="coolwarm", alpha=.4); ax[0].set_title("PCA, colored by diabetes")
ax[1].scatter(P[:, 0], P[:, 1], c=km.labels_, s=2, cmap="viridis", alpha=.4); ax[1].set_title("PCA, colored by k-means cluster")
plt.tight_layout(); plt.savefig("figures/final_exploration.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 4. Years: did some years have more diabetics?
# Here we **use the survey weights** so each percentage is an estimate for all US adults, not just the people who answered. BRFSS asks its diabetes question every year but our data has 2021 and 2023; NHIS has every year from 2019 to 2024.

# %%
def wrate(g, col="Diabetes"):
    g = g[g[col].notna()]
    return 100 * np.average(g[col], weights=g.Weight) if len(g) else np.nan  # nan = question not asked that year
years = (df.groupby(["Survey", "Year"]).apply(lambda g: pd.Series({
            "people": len(g), "diabetes_%_weighted": round(wrate(g), 2), "diabetes_%_raw": round(100 * g.Diabetes.mean(), 2),
            "US_adults_with_diabetes_millions": round((g.Weight * g.Diabetes).sum() / 1e6, 1)})).reset_index())
print(years.to_string(index=False)); years.to_csv("results/year_rates.csv", index=False)

# %%
plt.figure(figsize=(7, 3.8))
for sv, c in [("NHIS", BLUE), ("BRFSS", ORANGE)]:
    t = years[years.Survey == sv]; plt.plot(t.Year, t["diabetes_%_weighted"], "o-", color=c, label=sv, lw=2)
    for x, y in zip(t.Year, t["diabetes_%_weighted"]): plt.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
plt.ylabel("% of US adults (weighted)"); plt.title("Diagnosed diabetes by year"); plt.legend(); plt.ylim(8, 13.5)
plt.tight_layout(); plt.savefig("figures/final_years.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# Is the rise just because the population is getting older? Compare the same age bands in BRFSS 2021 vs 2023, and NHIS 2019 vs 2024.

# %%
band = pd.cut(df.Age, [0, 4, 8, 10, 13], labels=["18-34", "35-54", "55-64", "65+"])
ages = (df.assign(band=band).query("(Survey=='BRFSS') or Year in (2019, 2024)")
          .groupby(["band", "Survey", "Year"], observed=True).apply(wrate).round(2).unstack(["Survey", "Year"]))
print(ages.to_string()); ages.to_csv("results/age_band_rates.csv")
risk = (df.groupby(["Survey", "Year"]).apply(lambda g: pd.Series({c: round(wrate(g, c), 1) for c in ["HighBP", "Smoker", "PhysActivity"]}
          | {"Obese (BMI>=30)": round(wrate(g.assign(Ob=(g.BMI >= 30).where(g.BMI.notna())), "Ob"), 1)})))
print("\nWeighted % of adults with each risk factor:\n" + risk.to_string())

# %% [markdown]
# ## 5. Train the five models
# Same five models as Stage 2, same settings, now on 828,293 training people (80%) and tested on 207,074 people (20%) they never saw. `class_weight="balanced"` tells each model to care about the 13% diabetic minority as much as the majority (AdaBoost has no such option, so we give it per-person weights instead).

# %%
X, y = df[FEATURES], df.Diabetes
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"Train: {len(X_train):,}  Test: {len(X_test):,}  Diabetic in test: {y_test.mean():.1%}")
def fill(): return SimpleImputer(strategy="most_frequent", add_indicator=True)
def make(name):
    return {"Logistic Regression": lambda: make_pipeline(fill(), StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
            "Decision Tree": lambda: make_pipeline(fill(), DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42)),
            "Random Forest": lambda: make_pipeline(fill(), RandomForestClassifier(n_estimators=100, max_depth=12, max_samples=0.25,
                                                         class_weight="balanced", n_jobs=-1, random_state=42)),
            "AdaBoost": lambda: make_pipeline(fill(), AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=42)),
            "Gradient Boosting": lambda: make_pipeline(fill(), HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                         class_weight="balanced", random_state=42))}[name]()
NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]
def fit(name, Xa, ya):
    m = make(name)
    if name == "AdaBoost": return m.fit(Xa, ya, adaboostclassifier__sample_weight=compute_sample_weight("balanced", ya))
    return m.fit(Xa, ya)
def scores(y_true, p, cut=0.5):
    yh = p >= cut
    return {"ROC-AUC": roc_auc_score(y_true, p), "Recall": recall_score(y_true, yh), "Precision": precision_score(y_true, yh),
            "F1": f1_score(y_true, yh), "Accuracy": accuracy_score(y_true, yh)}

models, test_p, secs = {}, pd.DataFrame(index=X_test.index), {}
for n in NAMES:
    t = time.time(); models[n] = fit(n, X_train, y_train); secs[n] = time.time() - t
    test_p[n] = models[n].predict_proba(X_test)[:, 1]
single = pd.DataFrame({n: scores(y_test, test_p[n]) for n in NAMES}).T.round(4)
single["Train seconds"] = pd.Series(secs).round(1)
print(single.to_string())
print(f"\n'Always say no' baseline accuracy: {1 - y_test.mean():.1%}  (why accuracy is the wrong score here)")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in NAMES:
    fpr, tpr, _ = roc_curve(y_test, test_p[n]); ax[0].plot(fpr, tpr, label=f"{n} ({single.loc[n, 'ROC-AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], "--", color=GRAY); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate (recall)")
ax[0].set_title("ROC curves (test set)"); ax[0].legend(fontsize=8)
cm = confusion_matrix(y_test, test_p["Gradient Boosting"] >= .5)
ax[1].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax[1].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax[1].set_xticks([0, 1], ["Predicted no", "Predicted yes"]); ax[1].set_yticks([0, 1], ["Actually no", "Actually yes"])
ax[1].set_title("Gradient Boosting confusion matrix")
plt.tight_layout(); plt.savefig("figures/final_roc_cm.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 6. Cross-validation (5 folds)
# Split the training set into 5 parts; train on 4, predict the 5th, rotate. Every training person gets a prediction from a model that never saw them. These "out-of-fold" predictions give us the cross-validated score **and** they are exactly what stacking needs in section 7, so we only train once.

# %%
skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof = pd.DataFrame(index=X_train.index, columns=NAMES, dtype=float)
fold_auc = {n: [] for n in NAMES}
t0 = time.time()
for n in NAMES:
    for tr, va in skf.split(X_train, y_train):
        m = fit(n, X_train.iloc[tr], y_train.iloc[tr])
        oof.iloc[va, NAMES.index(n)] = m.predict_proba(X_train.iloc[va])[:, 1]
        fold_auc[n].append(roc_auc_score(y_train.iloc[va], oof.iloc[va][n]))
cv = pd.DataFrame({"CV ROC-AUC mean": {n: np.mean(v) for n, v in fold_auc.items()}, "std": {n: np.std(v) for n, v in fold_auc.items()}}).round(4)
print(cv.to_string()); print(f"({time.time() - t0:.0f} s)")

# %% [markdown]
# ## 7. Combining the models
# The professor asked: *if Gradient Boosting is the best, do we throw the other four out?* We tried three ways to combine all five:
# * **Soft voting:** average the five risk scores.
# * **Stacking with Logistic Regression:** a sixth model learns how much to trust each of the five, using the out-of-fold predictions (so it never learns from a model that memorized the person).
# * **Stacking with Naive Bayes:** same idea, but Naive Bayes on the five predicted risks.

# %%
combo_p = pd.DataFrame(index=X_test.index)
combo_p["Soft voting"] = test_p[NAMES].mean(axis=1)
stack_lr = LogisticRegression(class_weight="balanced").fit(oof[NAMES], y_train.loc[oof.index])
combo_p["Stacking (Logistic Regression)"] = stack_lr.predict_proba(test_p[NAMES])[:, 1]
stack_nb = GaussianNB(priors=[.5, .5]).fit(oof[NAMES], y_train.loc[oof.index])
combo_p["Stacking (Naive Bayes)"] = stack_nb.predict_proba(test_p[NAMES])[:, 1]
allres = pd.concat([single.drop(columns="Train seconds"),
                    pd.DataFrame({c: scores(y_test, combo_p[c]) for c in combo_p}).T]).round(4)
print(allres.sort_values("ROC-AUC", ascending=False).to_string())
allres.to_csv("results/all_models.csv")
print("\nHow much the stacker trusts each model:", dict(zip(NAMES, stack_lr.coef_[0].round(2))))

# %% [markdown]
# **Why didn't combining win?** Combining only helps when models make *different* mistakes. Below: how similar the five risk scores are, and how often all five agree.

# %%
cor = test_p[NAMES].corr()
votes = (test_p[NAMES] >= .5).sum(axis=1)
agree = ((votes == 0) | (votes == 5)).mean()
print(f"All five models give the same yes/no answer for {agree:.1%} of test people")
print(f"Correlation between models' risk scores: {cor.values[np.triu_indices(5, 1)].min():.2f} to {cor.values[np.triu_indices(5, 1)].max():.2f}")
drop = {}
for n in NAMES:
    keep = [k for k in NAMES if k != n]
    m = LogisticRegression(class_weight="balanced").fit(oof[keep], y_train.loc[oof.index])
    drop[n] = round(roc_auc_score(y_test, m.predict_proba(test_p[keep])[:, 1]), 4)
print("Stacking ROC-AUC with one model removed:", drop)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].imshow(cor, cmap="Blues", vmin=.9, vmax=1)
for i in range(5):
    for j in range(5): ax[0].text(j, i, f"{cor.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
short = ["LR", "DT", "RF", "Ada", "GB"]
ax[0].set_xticks(range(5), short); ax[0].set_yticks(range(5), short); ax[0].set_title("Models' risk scores are ~96% alike")
order = allres.sort_values("ROC-AUC")
ax[1].barh(order.index, order["ROC-AUC"], color=[ORANGE if ("Stack" in i or "vot" in i) else BLUE for i in order.index])
ax[1].set_xlim(.82, .85); ax[1].set_title("Test ROC-AUC (orange = combined)")
for i, v in enumerate(order["ROC-AUC"]): ax[1].text(v + .0003, i, f"{v:.4f}", va="center", fontsize=8)
plt.tight_layout(); plt.savefig("figures/final_combining.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 8. Choosing the cutoff
# A model gives a risk score from 0 to 1; we call someone "diabetic" when the score passes a cutoff (0.5 so far). Moving the cutoff trades recall (diabetics we catch) for precision (how many flagged people really are diabetic). The dashboard has a slider for this.

# %%
p = test_p["Gradient Boosting"]; cuts = np.round(np.arange(.1, .95, .05), 2)
tr = pd.DataFrame([{"cutoff": c, "recall": recall_score(y_test, p >= c), "precision": precision_score(y_test, p >= c),
                    "flagged_%": (p >= c).mean() * 100} for c in cuts]).round(3)
print(tr.to_string(index=False)); tr.to_csv("results/cutoff_tradeoff.csv", index=False)
plt.figure(figsize=(6.5, 3.6)); plt.plot(tr.cutoff, tr.recall, "o-", color=BLUE, label="Recall"); plt.plot(tr.cutoff, tr.precision, "o-", color=ORANGE, label="Precision")
plt.axvline(.5, ls="--", color=GRAY); plt.xlabel("Cutoff"); plt.title("Gradient Boosting: recall vs precision"); plt.legend()
plt.tight_layout(); plt.savefig("figures/final_cutoff.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 9. Does a model from an older year still work?
# For a fair test we need the **same 21 questions** in both years, so we use the Stage 2 coding (the Kaggle "Diabetes Health Indicators" columns) which HCDD rebuilds exactly for BRFSS 2021 (236,378 people, matching the published 2021 file row for row). For each pair we hold out 20% of the newer year as the test set and compare a model trained on the **older** year with one trained on the **newer** year itself. Income uses the old 8-level scale in every year so the codes match. 2023 has no fruit or vegetable questions, so the 2021 to 2023 test leaves those two out.

# %%
k15 = pd.read_csv("diabetes_binary_health_indicators_BRFSS2015.csv").drop_duplicates()
kag = pd.read_csv("data/brfss_kaggle_style_2021_2023.csv.gz")
k21, k23 = kag[kag.Year == 2021].dropna().drop(columns="Year"), kag[kag.Year == 2023].drop(columns=["Year", "Fruits", "Veggies"]).dropna()
k21_noFV = pd.read_csv("data/brfss_kaggle_style_2021_2023.csv.gz").query("Year == 2021").drop(columns=["Year", "Fruits", "Veggies"]).dropna()
def year_test(old, new, label):
    cols = [c for c in new.columns if c != "Diabetes_binary"]
    new_tr, new_te = train_test_split(new, test_size=0.2, stratify=new.Diabetes_binary, random_state=42)
    rows = []
    for who, tr in [("older year", old), ("same year", new_tr)]:
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=42).fit(tr[cols], tr.Diabetes_binary)
        p = gb.predict_proba(new_te[cols])[:, 1]
        plain = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42).fit(tr[cols], tr.Diabetes_binary)
        rows.append({"test": label, "trained on": who, "train people": len(tr), **{k: round(v, 4) for k, v in scores(new_te.Diabetes_binary, p).items() if k in ("ROC-AUC", "Recall", "Precision")},
                     "predicted rate %": round(100 * plain.predict_proba(new_te[cols])[:, 1].mean(), 2), "actual rate %": round(100 * new_te.Diabetes_binary.mean(), 2)})
    return rows
cross = pd.DataFrame(year_test(k15, k21, "2015 -> 2021") + year_test(k21_noFV, k23, "2021 -> 2023"))
print(cross.to_string(index=False)); cross.to_csv("results/cross_year.csv", index=False)
k15_all = pd.read_csv("diabetes_binary_health_indicators_BRFSS2015.csv")
print(f"\nSame questions, raw rate (complete answers only): 2015 {k15_all.Diabetes_binary.mean():.1%} -> 2021 {k21.Diabetes_binary.mean():.1%} -> 2023 {k23.Diabetes_binary.mean():.1%}")

# %% [markdown]
# ## 10. What drives the prediction? (permutation importance)
# Shuffle one feature at a time and see how much Gradient Boosting's ROC-AUC drops. Bigger drop = the model leans on that feature more. (Computed on 20,000 test people to keep it fast.)

# %%
sm = X_test.sample(20_000, random_state=42)
pi = permutation_importance(models["Gradient Boosting"], sm, y_test.loc[sm.index], scoring="roc_auc", n_repeats=3, random_state=42, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
print(imp.sort_values(ascending=False).round(4).head(8).to_string()); imp.to_csv("results/importance.csv")
plt.figure(figsize=(6, 5)); plt.barh(imp.index, imp.values, color=BLUE); plt.title("Permutation importance (drop in ROC-AUC)")
plt.tight_layout(); plt.savefig("figures/final_importance.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 11. Does it work equally well for everyone?

# %%
meta = df.loc[X_test.index]
groups = {"Survey": meta.Survey, "Sex": meta.Sex.map({1: "Male", 2: "Female"}),
          "Race": meta.Race.map({1: "Hispanic", 2: "White", 3: "Black", 4: "Asian", 5: "Other/multiracial"}),
          "Age": pd.cut(meta.Age, [0, 4, 8, 10, 13], labels=["18-34", "35-54", "55-64", "65+"])}
rows = []
for gname, g in groups.items():
    for val in g.dropna().unique():
        m = (g == val).values
        rows.append({"group": gname, "value": val, "people": int(m.sum()), "diabetic %": round(100 * y_test[m].mean(), 1),
                     "ROC-AUC": round(roc_auc_score(y_test[m], p[m]), 3), "Recall": round(recall_score(y_test[m], p[m] >= .5), 3)})
fair = pd.DataFrame(rows); print(fair.to_string(index=False)); fair.to_csv("results/by_group.csv", index=False)

# %% [markdown]
# ## 12. Questions vs algorithms: what limits the score?
# All five models land between 0.833 and 0.845. Is that because the algorithms are similar, or because the **answers people give** only contain so much information? Test: keep the model fixed and change the questions instead.

# %%
def auc_with(cols):
    out = {}
    for n in ["Logistic Regression", "Gradient Boosting"]:
        m = fit(n, X_train[cols], y_train)
        out[n] = round(roc_auc_score(y_test, m.predict_proba(X_test[cols])[:, 1]), 4)
    return out
q = {"All 17 questions": FEATURES,
     "Without the 2 medicine questions": [c for c in FEATURES if c not in ("BPMeds", "CholMeds")],
     "Only age, BMI, general health, high BP": ["Age", "BMI", "GenHlth", "HighBP"],
     "Only age and BMI": ["Age", "BMI"]}
qa = pd.DataFrame({k: {"questions": len(v), **auc_with(v)} for k, v in q.items()}).T
print(qa.to_string()); qa.to_csv("results/questions_vs_models.csv")
print(f"\nGap between best and worst algorithm (all 17 questions): {single['ROC-AUC'].max() - single['ROC-AUC'].min():.3f}")
print(f"Gradient Boosting loss from dropping the 2 medicine questions: {qa.iloc[0]['Gradient Boosting'] - qa.iloc[1]['Gradient Boosting']:.3f}")

# %% [markdown]
# ## 13. What this tells us
# **The point.** Doctors can't blood-test everyone. A few survey questions could decide who should get tested. We asked how well survey answers can do that, and whether fancier or combined models help.
#
# 1. **Survey answers work as a screener.** ROC-AUC 0.845 means: pick one diabetic and one non-diabetic at random, and the model gives the diabetic the higher risk score 84.5% of the time. At the 0.5 cutoff it flags about a third of people and catches about 4 in 5 diabetics.
# 2. **The questions set the ceiling, not the algorithm.** The best and worst algorithm differ by only 0.012 ROC-AUC. Removing just the two medicine questions costs Gradient Boosting the same 0.012, and four questions alone (age, BMI, general health, high blood pressure) still reach 0.816, as good as our Stage 2 best with 21 questions. To do better you need new information (blood sugar, family history, waist size), not a fancier model.
# 3. **That is also why combining failed.** All five models see the same 17 answers, so they learn the same pattern and make the same mistakes (same answer for 87.6% of people). Ensembles help when their members see or learn different things.
# 4. **The weaker models are not failures.** Five very different methods reaching 0.833 to 0.845 shows the pattern is real, not a quirk of one method. Logistic Regression nearly matching means risk mostly *adds up* (each risk factor adds a bit); boosting's small extra comes from combinations (for example, BMI mattering more at some ages). Pick by purpose: Gradient Boosting for the best score, Logistic Regression for a screener a clinic must explain (7x faster, each answer adds points), a Decision Tree for a printable flowchart.
# 5. **Diabetes is rising for real.** 9.4% to 10.0% of adults (NHIS 2019 to 2024), 11.4% to 12.05% (BRFSS 2021 to 2023), and higher within every age band, so it is not just an older population. Which survey you use moves the number by about 2 points, so only compare like with like.
# 6. **Models age.** A 2015 model still ranks 2021 people correctly but under-predicts how many are diabetic, so a real screener needs re-calibrating every few years.
# 7. **Know who it misses.** Only 34% of diabetics aged 18 to 34 are caught; they rarely have the age, blood-pressure and cholesterol signals the model relies on.
