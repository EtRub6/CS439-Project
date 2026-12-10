# Builds the two small files in data/ from the HCDD v0.2.1 downloads (Zenodo record 24367890).
# You only need this to rebuild them; they are already in the repo.
#   1. Download hcdd_brfss_v0.2.1.parquet and hcdd_nhis_v0.2.1.parquet (or the .csv versions) into data/raw/
#   2. pip install pyarrow   (only needed for the .parquet files)
#   3. python prepare_data.py
import os
import pandas as pd

RAW = "data/raw"


def read(name):
    for ext, reader in [("parquet", pd.read_parquet), ("csv", lambda p: pd.read_csv(p, low_memory=False))]:
        for stem in (f"hcdd_{name}_v0.2.1", f"hcdd_{name}_v0_2_1"):
            path = os.path.join(RAW, f"{stem}.{ext}")
            if os.path.exists(path):
                return reader(path)
    raise FileNotFoundError(f"Put the HCDD {name} file in {RAW}/")


brfss, nhis = read("brfss"), read("nhis")

# ---- File 1: both surveys, the 17 questions they share (about 1.04 million people) ----
RENAME = {"age_group": "Age", "sex": "Sex", "race_ethnicity": "Race", "education": "Education", "smoker_100cig": "Smoker",
          "general_health": "GenHlth", "health_insurance": "Insurance", "usual_care_place": "UsualCare", "bmi_self": "BMI",
          "bp_med_now": "BPMeds", "lipid_med_now": "CholMeds", "chd_mi_self": "HeartDisease", "stroke_self": "Stroke",
          "hypertension_self": "HighBP", "dyslipidemia_self": "HighChol", "depression_self": "Depression",
          "pa_ltpa_any": "PhysActivity", "diabetes_self": "Diabetes", "source": "Survey", "release": "Year", "wt_interview": "Weight"}
both = pd.concat([brfss, nhis], ignore_index=True)
both = both[both.diabetes_self.notna() & both.age_group.notna()]  # need the answer and an adult age group
pooled = both[list(RENAME)].rename(columns=RENAME)
pooled = pooled[["Survey", "Year", "Weight"] + [c for c in pooled.columns if c not in ("Survey", "Year", "Weight", "Diabetes")] + ["Diabetes"]]
pooled["Year"] = pooled.Year.astype(int)
pooled["BMI"], pooled["Weight"] = pooled.BMI.round(1), pooled.Weight.round(1)
for c in pooled.columns.drop(["Survey", "BMI", "Weight"]):
    pooled[c] = pooled[c].astype("Int16")
pooled.to_csv("data/pooled_2019_2024.csv.gz", index=False)
print("pooled:", len(pooled), "people")

# ---- File 2: BRFSS 2021 and 2023 in the Stage 2 (Kaggle) coding, for the year-to-year test ----
KAGGLE = {"Diabetes_binary": "diabetes_self", "HighBP": "hypertension_self", "HighChol": "dyslipidemia_self",
          "CholCheck": "cholesterol_check_5y", "BMI": "bmi_self", "Smoker": "smoker_100cig", "Stroke": "stroke_self",
          "HeartDiseaseorAttack": "chd_mi_self", "PhysActivity": "pa_ltpa_any", "Fruits": "fruit_daily", "Veggies": "vegetable_daily",
          "HvyAlcoholConsump": "heavy_drinking", "AnyHealthcare": "health_insurance", "NoDocbcCost": "cost_barrier_doctor_12m",
          "GenHlth": "general_health", "MentHlth": "mental_unhealthy_days_30d", "PhysHlth": "physical_unhealthy_days_30d",
          "DiffWalk": "difficulty_walking", "Sex": "sex", "Age": "age_group", "Education": "education_6",
          "Income": "household_income_8"}  # 8-level income, same scale as the 2015 file
parts = []
for year in (2021, 2023):
    cols = [k for k in KAGGLE if not (year == 2023 and k in ("Fruits", "Veggies"))]  # not asked in 2023
    x = brfss[brfss.release == year][[KAGGLE[c] for c in cols]].copy()
    x.columns = cols
    x = x.dropna()  # complete answers only, like the 2015 file
    x["Sex"] = (x.Sex == 1).astype(int)  # 2015 file: 1 = male, 0 = female
    x["BMI"] = x.BMI.round()
    x.insert(0, "Year", year)
    parts.append(x)
kag = pd.concat(parts, ignore_index=True)
for c in kag.columns:
    kag[c] = kag[c].astype("Int16")
kag.to_csv("data/brfss_kaggle_style_2021_2023.csv.gz", index=False)
print("Kaggle-style:", kag.groupby("Year").size().to_dict())
