# CS 439 Group 70: Diabetes prediction dashboard (final version)
# Run with:  streamlit run app.py
# Needs data/pooled_2019_2024.csv.gz. The results/ folder (made by the notebook) adds the stacking results.
import os
import time
import joblib
import sklearn
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

st.set_page_config(page_title="Diabetes Prediction: Ensemble Model Comparison", layout="wide")
DATA = "data/pooled_2019_2024.csv.gz"
MODEL_DIR = "saved_models"  # trained models are saved here so later starts load them in about a second
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]
VOTING = "Soft voting (average of all 5)"
FEATURES = ["Age", "Sex", "Race", "Education", "Smoker", "GenHlth", "Insurance", "UsualCare", "BMI",
            "BPMeds", "CholMeds", "HeartDisease", "Stroke", "HighBP", "HighChol", "Depression", "PhysActivity"]
# Default settings (same as the notebook). None = setting doesn't apply to that model.
DEFAULT_TREES = {"Logistic Regression": None, "Decision Tree": None, "Random Forest": 100, "AdaBoost": 200, "Gradient Boosting": 300}
DEFAULT_DEPTH = {"Logistic Regression": None, "Decision Tree": 8, "Random Forest": 12, "AdaBoost": 1, "Gradient Boosting": None}
COLORS = {"No": "#2E86AB", "Yes": "#D1495B"}


@st.cache_data
def load_data():
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["Diabetes"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)  # same split as the notebook
    return df, X_train, X_test, y_train, y_test


def build_model(name, n_trees, depth):
    fill = SimpleImputer(strategy="most_frequent", add_indicator=True)  # missing answer -> most common answer + a "was missing" flag
    if name == "Logistic Regression":
        return make_pipeline(fill, StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    if name == "Decision Tree":
        return make_pipeline(fill, DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=42))
    if name == "Random Forest":
        return make_pipeline(fill, RandomForestClassifier(n_estimators=n_trees, max_depth=depth, max_samples=0.25,
                                                          class_weight="balanced", n_jobs=-1, random_state=42))
    if name == "AdaBoost":
        return make_pipeline(fill, AdaBoostClassifier(DecisionTreeClassifier(max_depth=depth), n_estimators=n_trees, random_state=42))
    return make_pipeline(fill, HistGradientBoostingClassifier(max_iter=n_trees, learning_rate=0.08, class_weight="balanced", random_state=42))


@st.cache_resource  # each (model, settings) combination is trained once, then reused instantly
def train(name, n_trees, depth):
    # 1) Already trained and saved on disk? Load it instead of retraining.
    path = os.path.join(MODEL_DIR, f"final_{name.replace(' ', '_')}_trees{n_trees}_depth{depth}_sk{sklearn.__version__}.joblib")
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass  # unreadable file: retrain
    # 2) Otherwise train it, then save it for next time.
    df, X_train, X_test, y_train, y_test = load_data()
    model = build_model(name, n_trees, depth)
    start = time.time()
    if name == "AdaBoost":  # AdaBoost has no class_weight option, so we pass balanced per-person weights
        model.fit(X_train, y_train, adaboostclassifier__sample_weight=compute_sample_weight("balanced", y_train))
    else:
        model.fit(X_train, y_train)
    train_time = time.time() - start
    prob = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)  # risk score for every test person
    sample = X_test.sample(3000, random_state=0)  # feature importance: shuffle one column, see how much ROC-AUC drops
    pi = permutation_importance(model, sample, y_test.loc[sample.index], scoring="roc_auc", n_repeats=2, random_state=0)
    importance = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
    result = {"model": model, "prob": prob, "train_time": train_time, "importance": importance}
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(result, path, compress=3)
    return result


def score(y, p, cut):
    yh = p >= cut
    return {"ROC-AUC": roc_auc_score(y, p), "Recall": recall_score(y, yh, zero_division=0),
            "Precision": precision_score(y, yh, zero_division=0), "F1": f1_score(y, yh, zero_division=0),
            "Accuracy": accuracy_score(y, yh), "Flagged": yh.mean()}


@st.cache_data
def typical_person():
    return load_data()[1].mode().iloc[0].to_dict()  # most common answer to every question


def weighted_rate(g):
    return 100 * np.average(g["Diabetes"], weights=g["Weight"])


df, X_train, X_test, y_train, y_test = load_data()
with st.spinner("Loading models. The very first run trains all 5 on 828,293 people (a few minutes, AdaBoost is the slow one); "
                "after that they load from disk in seconds."):
    defaults = {m: train(m, DEFAULT_TREES[m], DEFAULT_DEPTH[m]) for m in MODELS}
voting_prob = sum(defaults[m]["prob"] for m in MODELS) / len(MODELS)

# ---------------- Sidebar ----------------
st.sidebar.header("Controls")
model_name = st.sidebar.selectbox("Model", MODELS + [VOTING], index=4)
n_trees = DEFAULT_TREES.get(model_name)
depth = DEFAULT_DEPTH.get(model_name)
if n_trees is not None:
    n_trees = st.sidebar.slider("Number of trees", 10, 300, n_trees, step=10)
if depth is not None:
    depth = st.sidebar.slider("Max tree depth", 1, 20, depth)
if model_name in MODELS and n_trees is None and depth is None:
    st.sidebar.caption("This model has no tree settings.")
cutoff = st.sidebar.slider("Cutoff: call someone diabetic when risk score is at least", 0.05, 0.90, 0.50, step=0.05,
                           help="Lower cutoff = catch more diabetics (recall up) but more false alarms (precision down).")
st.sidebar.divider()
st.sidebar.subheader("Filter people")
surveys = st.sidebar.multiselect("Survey", ["BRFSS", "NHIS"], default=["BRFSS", "NHIS"])
yr = st.sidebar.select_slider("Years", options=list(range(2019, 2025)), value=(2019, 2024))
st.sidebar.caption("BRFSS: 2021 and 2023. NHIS: every year 2019-2024. The filter changes the charts and the test-set scores; "
                   "the models themselves are always trained on everyone.")
x_feat = st.sidebar.selectbox("Scatter x-axis", FEATURES, index=FEATURES.index("BMI"))
y_feat = st.sidebar.selectbox("Scatter y-axis", FEATURES, index=FEATURES.index("Age"))

start = time.time()
if model_name == VOTING:
    prob, model, importance, train_time = voting_prob, None, None, sum(defaults[m]["train_time"] for m in MODELS)
else:
    r = train(model_name, n_trees, depth)  # instant if these settings were trained before
    prob, model, importance, train_time = r["prob"], r["model"], r["importance"], r["train_time"]
update_time = time.time() - start

keep = df["Survey"].isin(surveys) & df["Year"].between(*yr)
view = df[keep]
test_idx = X_test.index[keep.loc[X_test.index].values]
if len(view) == 0 or y_test.loc[test_idx].nunique() < 2:
    st.warning("No people match this filter. Pick at least one survey and a year range that survey covers.")
    st.stop()
s = score(y_test.loc[test_idx], prob.loc[test_idx], cutoff)

# ---------------- Header ----------------
st.title("Diabetes Prediction: Ensemble Model Comparison")
st.caption("CS 439 Group 70 · CDC BRFSS 2021 & 2023 and NHIS 2019-2024 (harmonized by HCDD v0.2.1)")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("People in view", f"{len(view):,}")
c2.metric("Diagnosed diabetes (US adults, weighted)", f"{weighted_rate(view):.1f}%")
c3.metric(f"ROC-AUC", f"{s['ROC-AUC']:.3f}", help=model_name)
c4.metric(f"Recall at cutoff {cutoff:.2f}", f"{s['Recall']:.1%}")
c5.metric(f"Precision at cutoff {cutoff:.2f}", f"{s['Precision']:.1%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Data Overview", "Years", "Model Comparison", "Model Details", "Try a Prediction"])

with tab1:
    left, right = st.columns(2)
    with left:
        col = st.selectbox("Diabetes rate by", ["Age", "BMI", "GenHlth", "Education", "Race", "HighBP", "BPMeds", "PhysActivity"])
        grp = pd.cut(view["BMI"], [0, 18.5, 25, 30, 35, 40, 100]).astype(str) if col == "BMI" else view[col]
        rate = (view.groupby(grp, observed=True)["Diabetes"].mean() * 100).reset_index(name="% diabetic")
        st.plotly_chart(px.bar(rate, x=rate.columns[0], y="% diabetic", title=f"Share with diabetes by {col} (raw, people in view)",
                               labels={rate.columns[0]: col}), width="stretch")
    with right:
        sample = view.sample(min(5000, len(view)), random_state=0).assign(Diabetes=lambda d: d["Diabetes"].map({0: "No", 1: "Yes"}))
        st.plotly_chart(px.scatter(sample, x=x_feat, y=y_feat, color="Diabetes", opacity=0.5, color_discrete_map=COLORS,
                                   title=f"{y_feat} vs {x_feat} (random 5,000 people)"), width="stretch")
    corr = view[FEATURES + ["Diabetes"]].corr()["Diabetes"].drop("Diabetes").sort_values()
    fig = px.bar(x=corr.values, y=corr.index, orientation="h", title="Correlation with diabetes",
                 labels={"x": "correlation", "y": ""}, height=550)
    fig.update_yaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

with tab2:
    st.write("Rates use the **survey weights**, so each number estimates the share of **all US adults** told they have diabetes.")
    yrs = df.groupby(["Survey", "Year"]).apply(weighted_rate).rename("% diabetic").reset_index()
    fig = px.line(yrs, x="Year", y="% diabetic", color="Survey", markers=True, text=yrs["% diabetic"].round(1),
                  title="Diagnosed diabetes by year", color_discrete_map={"NHIS": "#2E86AB", "BRFSS": "#E07A2F"})
    fig.update_traces(textposition="top center")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
    band = pd.cut(df["Age"], [0, 4, 8, 10, 13], labels=["18-34", "35-54", "55-64", "65+"])
    ab = (df.assign(Ages=band).query("Survey == 'BRFSS'").groupby(["Ages", "Year"], observed=True).apply(weighted_rate)
            .rename("% diabetic").reset_index())
    ab["Year"] = ab["Year"].astype(str)
    st.plotly_chart(px.bar(ab, x="Ages", y="% diabetic", color="Year", barmode="group",
                           title="BRFSS: the rate went up in every age group, 2021 to 2023 (so it is not just an older population)"),
                    width="stretch")
    if os.path.exists("results/cross_year.csv"):
        st.subheader("Does a model from an older year still work?")
        st.dataframe(pd.read_csv("results/cross_year.csv"), width="stretch", hide_index=True)
        st.caption("Same 21 questions in every year (Stage 2 coding). The older-year model scores almost the same ROC-AUC, "
                   "but predicts a slightly lower rate than the real one, because diabetes became more common.")

with tab3:
    base_acc = (y_test.loc[test_idx] == 0).mean()
    st.write(f"A model that always says **no diabetes** gets {base_acc:.1%} accuracy but catches **0%** of diabetics, "
             f"so we compare on **ROC-AUC** and **recall**. Scores below use cutoff **{cutoff:.2f}** and the people in the filter.")
    rows = {m: score(y_test.loc[test_idx], defaults[m]["prob"].loc[test_idx], cutoff) for m in MODELS}
    rows[VOTING] = score(y_test.loc[test_idx], voting_prob.loc[test_idx], cutoff)
    table = pd.DataFrame(rows).T.drop(columns="Flagged")
    st.dataframe(table.style.format("{:.3f}").highlight_max(subset=["ROC-AUC"], props="background-color: #2e7d32; color: white; font-weight: bold"), width="stretch")
    long = table[["Precision", "Recall", "F1", "ROC-AUC"]].reset_index(names="Model").melt(id_vars="Model", var_name="Metric", value_name="Score")
    st.plotly_chart(px.bar(long, x="Metric", y="Score", color="Model", barmode="group"), width="stretch")
    if os.path.exists("results/all_models.csv"):
        st.subheader("Stacking results (from the notebook, everyone, cutoff 0.50)")
        st.dataframe(pd.read_csv("results/all_models.csv", index_col=0).sort_values("ROC-AUC", ascending=False)
                     .style.format("{:.4f}"), width="stretch")
        st.caption("Stacking trains a 6th model on the 5 models' out-of-fold risk scores. It ties Gradient Boosting: the 5 models "
                   "agree on almost 9 in 10 people, so there is little left for a combiner to fix.")
    agree = ((sum((defaults[m]["prob"].loc[test_idx] >= cutoff).astype(int) for m in MODELS)) % 5 == 0).mean()
    st.info(f"At this cutoff, all 5 models give the same answer for **{agree:.1%}** of the people in view.")

with tab4:
    settings = [f"trees = {n_trees}" if n_trees else None, f"max depth = {depth}" if depth else None]
    st.subheader(f"{model_name}  ({', '.join(x for x in settings if x) or 'default settings'}), cutoff {cutoff:.2f}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{s['Accuracy']:.3f}")
    m2.metric("Precision", f"{s['Precision']:.3f}")
    m3.metric("Recall", f"{s['Recall']:.3f}")
    m4.metric("F1", f"{s['F1']:.3f}")
    m5.metric("ROC-AUC", f"{s['ROC-AUC']:.3f}")
    left, right = st.columns(2)
    with left:
        cm = confusion_matrix(y_test.loc[test_idx], prob.loc[test_idx] >= cutoff)
        st.plotly_chart(px.imshow(cm, text_auto=",", x=["Pred: no", "Pred: diabetes"], y=["Actual: no", "Actual: diabetes"],
                                  color_continuous_scale="Blues", title="Confusion matrix (test set)"), width="stretch")
    with right:
        cuts = np.round(np.arange(0.05, 0.91, 0.05), 2)  # above 0.90 almost nobody is flagged, so precision is undefined
        yt, pt = y_test.loc[test_idx], prob.loc[test_idx]
        curve = pd.DataFrame([{"Cutoff": c, "Recall": recall_score(yt, pt >= c, zero_division=0),
                               "Precision": precision_score(yt, pt >= c, zero_division=0)} for c in cuts])
        fig = px.line(curve.melt(id_vars="Cutoff", var_name="Score"), x="Cutoff", y="value", color="Score", markers=True,
                      title="Moving the cutoff: recall vs precision")
        fig.add_vline(x=cutoff, line_dash="dash")
        st.plotly_chart(fig, width="stretch")
    if importance is not None:
        top = importance.tail(10)
        fig = px.bar(x=top.values, y=top.index, orientation="h", title="Top 10 features (drop in ROC-AUC when shuffled)",
                     labels={"x": "importance", "y": ""})
        fig.update_yaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")
    st.caption(f"This update took {update_time:.2f} s. Training took {train_time:.1f} s. A new slider setting trains that model once "
               "and saves it, so after that it loads instantly, even after a restart. The cutoff and filters never retrain anything.")

with tab5:
    st.write(f"Using **{model_name}**. Set some answers; everything else uses the most common answer in the data.")
    a, b = st.columns(2)
    person = typical_person()
    person["BMI"] = a.slider("BMI", 15, 60, 28)
    person["Age"] = a.slider("Age group (1 = 18-24 ... 13 = 80+)", 1, 13, 8)
    person["GenHlth"] = a.slider("General health (1 = excellent ... 5 = poor)", 1, 5, 3)
    person["HighBP"] = int(b.checkbox("Told they have high blood pressure"))
    person["BPMeds"] = int(b.checkbox("Takes blood pressure medicine"))
    person["HighChol"] = int(b.checkbox("Told they have high cholesterol"))
    person["CholMeds"] = int(b.checkbox("Takes cholesterol medicine"))
    person["HeartDisease"] = int(b.checkbox("Heart disease or heart attack"))
    person["PhysActivity"] = int(b.checkbox("Exercised in the past month", value=True))
    one = pd.DataFrame([person])[FEATURES]
    t = time.time()
    if model_name == VOTING:
        risk = np.mean([defaults[m]["model"].predict_proba(one)[0, 1] for m in MODELS])
    else:
        risk = model.predict_proba(one)[0, 1]
    st.metric("Predicted risk score", f"{risk:.0%}", delta="flagged as diabetic" if risk >= cutoff else "not flagged",
              delta_color="inverse" if risk >= cutoff else "normal")
    st.caption(f"Computed in {(time.time() - t) * 1000:.0f} ms. Models were trained with balanced weights, so this is a "
               "relative risk score, not a real-world probability.")
