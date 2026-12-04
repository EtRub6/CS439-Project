# CS 439 Group 70: Diabetes prediction dashboard
# Run with:  streamlit run app.py   (the CSV must be in the same folder)
import os
import time
import joblib
import sklearn
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

st.set_page_config(page_title="Diabetes Prediction: Ensemble Model Comparison", layout="wide")
CSV = "diabetes_binary_health_indicators_BRFSS2015.csv"
MODEL_DIR = "saved_models"  # trained models are saved here so later starts load them in about a second
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting"]
# Default settings (same as the notebook). None = setting doesn't apply to that model.
DEFAULT_TREES = {"Logistic Regression": None, "Decision Tree": None, "Random Forest": 100, "AdaBoost": 200, "Gradient Boosting": 300}
DEFAULT_DEPTH = {"Logistic Regression": None, "Decision Tree": 8, "Random Forest": 12, "AdaBoost": 1, "Gradient Boosting": None}


@st.cache_data
def load_data():
    df = pd.read_csv(CSV).drop_duplicates()
    y = df["Diabetes_binary"].astype(int)
    X = df.drop(columns="Diabetes_binary")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    return df, X, X_train, X_test, y_train, y_test


def build_model(name, n_trees, depth):
    if name == "Logistic Regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=50, class_weight="balanced", random_state=42)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=n_trees, max_depth=depth, min_samples_leaf=20,
                                      class_weight="balanced", n_jobs=-1, random_state=42)
    if name == "AdaBoost":
        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=depth), n_estimators=n_trees, random_state=42)
    return HistGradientBoostingClassifier(max_iter=n_trees, learning_rate=0.08, class_weight="balanced", random_state=42)


@st.cache_resource  # each (model, settings) combination is trained once, then reused instantly
def train(name, n_trees, depth):
    # 1) Already trained and saved on disk? Load it instead of retraining.
    #    (sklearn version is in the file name, so a different install never loads an incompatible file.)
    path = os.path.join(MODEL_DIR, f"{name.replace(' ', '_')}_trees{n_trees}_depth{depth}_sk{sklearn.__version__}.joblib")
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass  # corrupted or unreadable file: fall through and retrain
    # 2) Otherwise train it, then save it for next time.
    df, X, X_train, X_test, y_train, y_test = load_data()
    model = build_model(name, n_trees, depth)
    start = time.time()
    if name == "AdaBoost":  # AdaBoost has no class_weight option, so we pass balanced sample weights
        model.fit(X_train, y_train, sample_weight=compute_sample_weight("balanced", y_train))
    else:
        model.fit(X_train, y_train)
    train_time = time.time() - start
    pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    scores = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
              "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
              "ROC-AUC": roc_auc_score(y_test, prob), "Train time (s)": train_time}
    sample = X_test.sample(3000, random_state=0)  # feature importance: shuffle one column, see how much ROC-AUC drops
    pi = permutation_importance(model, sample, y_test.loc[sample.index], scoring="roc_auc", n_repeats=2, random_state=0)
    importance = pd.Series(pi.importances_mean, index=X.columns).sort_values()
    result = (model, scores, confusion_matrix(y_test, pred), importance)
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(result, path, compress=3)
    return result


df, X, X_train, X_test, y_train, y_test = load_data()

# Look-ahead: train all 5 models at default settings when the app starts, so the main views are instant
with st.spinner("Loading models (the very first run trains them, about 30 seconds; after that they load from disk)..."):
    defaults = {m: train(m, DEFAULT_TREES[m], DEFAULT_DEPTH[m]) for m in MODELS}

# ---------------- Sidebar ----------------
st.sidebar.header("Controls")
model_name = st.sidebar.selectbox("Model", MODELS, index=4)
n_trees, depth = DEFAULT_TREES[model_name], DEFAULT_DEPTH[model_name]
if n_trees is not None:
    n_trees = st.sidebar.slider("Number of trees", 10, 300, n_trees, step=10)
else:
    st.sidebar.caption("Number of trees: not used by this model")
if depth is not None:
    depth = st.sidebar.slider("Max tree depth", 1, 20, depth)
else:
    st.sidebar.caption("Max tree depth: not used by this model")
x_feat = st.sidebar.selectbox("Scatter x-axis", list(X.columns), index=list(X.columns).index("BMI"))
y_feat = st.sidebar.selectbox("Scatter y-axis", list(X.columns), index=list(X.columns).index("Age"))

start = time.time()
model, scores, cm, importance = train(model_name, n_trees, depth)  # instant if these settings were trained before
update_time = time.time() - start

# ---------------- Header ----------------
st.title("Diabetes Prediction: Ensemble Model Comparison")
st.caption("CS 439 Group 70 · CDC Diabetes Health Indicators (BRFSS 2015)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("People (after removing duplicates)", f"{len(df):,}")
c2.metric("Have diabetes", f"{df['Diabetes_binary'].mean():.1%}")
c3.metric(f"{model_name} ROC-AUC", f"{scores['ROC-AUC']:.3f}")
c4.metric(f"{model_name} recall", f"{scores['Recall']:.1%}")

tab1, tab2, tab3, tab4 = st.tabs(["Data Overview", "Model Comparison", "Model Details", "Try a Prediction"])
plot_df = df.assign(Diabetes=df["Diabetes_binary"].map({0: "No", 1: "Yes"}))
COLORS = {"No": "#2E86AB", "Yes": "#D1495B"}

with tab1:
    left, right = st.columns(2)
    with left:
        col = st.selectbox("Histogram feature", ["BMI", "Age", "GenHlth", "Income", "PhysHlth", "MentHlth", "Education"])
        st.plotly_chart(px.histogram(plot_df, x=col, color="Diabetes", barmode="overlay", histnorm="probability density",
                                     opacity=0.6, color_discrete_map=COLORS), width="stretch")
    with right:
        sample = plot_df.sample(5000, random_state=0)
        st.plotly_chart(px.scatter(sample, x=x_feat, y=y_feat, color="Diabetes", opacity=0.5, color_discrete_map=COLORS,
                                   title=f"{y_feat} vs {x_feat} (random 5,000 people)"), width="stretch")
    corr = df.corr()["Diabetes_binary"].drop("Diabetes_binary").sort_values()
    fig = px.bar(x=corr.values, y=corr.index, orientation="h", title="Correlation with diabetes",
                 labels={"x": "correlation", "y": ""}, height=600)
    fig.update_yaxes(dtick=1)  # show every feature name
    st.plotly_chart(fig, width="stretch")

with tab2:
    base_acc = (y_test == 0).mean()
    st.write(f"A model that always says **no diabetes** gets {base_acc:.1%} accuracy but catches **0%** of diabetics, "
             "so we compare models on **recall** and **ROC-AUC**. (All models at default settings.)")
    table = pd.DataFrame({m: defaults[m][1] for m in MODELS}).T
    st.dataframe(table.style.format("{:.3f}"), width="stretch")
    long = table[["Precision", "Recall", "F1", "ROC-AUC"]].reset_index(names="Model").melt(
        id_vars="Model", var_name="Metric", value_name="Score")
    st.plotly_chart(px.bar(long, x="Metric", y="Score", color="Model", barmode="group"), width="stretch")

with tab3:
    settings = [f"trees = {n_trees}" if n_trees else None, f"max depth = {depth}" if depth else None]
    st.subheader(f"{model_name}  ({', '.join(s for s in settings if s) or 'default settings'})")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{scores['Accuracy']:.3f}")
    m2.metric("Precision", f"{scores['Precision']:.3f}")
    m3.metric("Recall", f"{scores['Recall']:.3f}")
    m4.metric("F1", f"{scores['F1']:.3f}")
    m5.metric("ROC-AUC", f"{scores['ROC-AUC']:.3f}")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.imshow(cm, text_auto=True, x=["Pred: no", "Pred: diabetes"], y=["Actual: no", "Actual: diabetes"],
                                  color_continuous_scale="Blues", title="Confusion matrix (test set)"), width="stretch")
    with right:
        top = importance.tail(10)
        fig = px.bar(x=top.values, y=top.index, orientation="h", title="Top 10 features (drop in ROC-AUC when shuffled)",
                     labels={"x": "importance", "y": ""})
        fig.update_yaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")
    st.caption(f"This update took {update_time:.2f} s. A new slider setting trains that model once "
               f"(training took {scores['Train time (s)']:.1f} s) and saves it, so after that it loads instantly, even after a restart.")

with tab4:
    st.write(f"Using **{model_name}**. Set a few answers; everything else uses the most common answer in the data.")
    a, b = st.columns(2)
    person = X.median().to_dict()
    person["BMI"] = a.slider("BMI", 12, 60, 28)
    person["Age"] = a.slider("Age group (1 = 18-24 ... 13 = 80+)", 1, 13, 8)
    person["GenHlth"] = a.slider("General health (1 = excellent ... 5 = poor)", 1, 5, 3)
    person["HighBP"] = int(b.checkbox("High blood pressure"))
    person["HighChol"] = int(b.checkbox("High cholesterol"))
    person["DiffWalk"] = int(b.checkbox("Difficulty walking"))
    person["PhysActivity"] = int(b.checkbox("Physically active", value=True))
    t = time.time()
    risk = model.predict_proba(pd.DataFrame([person])[X.columns])[0, 1]
    st.metric("Predicted risk score", f"{risk:.0%}")
    st.caption(f"Computed in {(time.time() - t) * 1000:.0f} ms. Models were trained with balanced weights, so this is a "
               "relative risk score, not a real-world probability.")
