# Demo Video Script (about 3.5 minutes)

## Before you record
1. In the project folder, run: `.\.venv\Scripts\python.exe -m streamlit run app.py`
2. **Wait for the first load to finish before recording.** The very first time, it trains all 5 models on 828,293 people, which takes a few minutes. After that it loads in seconds.
3. Click around once so every tab has loaded. Set the sidebar back to **Gradient Boosting**, cutoff **0.50**, both surveys, years 2019–2024.
4. **Recording:** open **Clipchamp** (built into Windows 11) → *Record & create* → *Screen*. Pick the browser window and turn the microphone on. Afterwards, in the editor, click *Captions → Turn on auto captions*, then export at 1080p. That covers the "captions or voice-over" requirement.
   - Alternative: Xbox Game Bar (**Win + Alt + R**) records the window with your mic.
5. Read the script at a normal pace. Each part says what to click (**[DO: ...]**).

---

### 0:00–0:20 · Intro (Data Overview tab)
**[DO: show the top of the dashboard]**
"Hi, we're Ethan Rubinstein and Laksh Trivedi, Group 70. Our project predicts whether a U.S. adult has been told they have diabetes, using survey answers. For the final version we grew the data to just over one million people from two CDC surveys, BRFSS and NHIS, and added combined models and a look at the yearly data."

### 0:20–0:50 · Data
**[DO: change "Diabetes rate by" to Age, then GenHlth]**
"Each row is one real person answering 17 questions. The diabetes rate rises steadily with age and with worse self-rated health. Down here is how strongly each question is correlated with diabetes. Medication for cholesterol and blood pressure are the strongest."

### 0:50–1:25 · Years tab
**[DO: click the Years tab]**
"Using the survey weights, these lines estimate the share of all U.S. adults with diagnosed diabetes. Both surveys go up: NHIS from 9.4 percent in 2019 to 10 percent in 2024, and BRFSS from 11.4 to about 12 percent between 2021 and 2023. The bar chart shows the rate rose in every age group, so it's not just an older population. And this table shows a model trained on 2015 still works on 2021 almost as well as a 2021 model, but it slightly under-predicts the rate."

### 1:25–2:05 · Model Comparison
**[DO: click Model Comparison and scroll slowly]**
"We trained five models on 828 thousand people and tested on 207 thousand. Gradient Boosting is the best, with a ROC-AUC of 0.845. Our professor asked whether we should throw out the other four, so we combined them: averaging their risks, and stacking with logistic regression and with Naive Bayes. None of them beat Gradient Boosting. As this box shows, all five models give the same answer for almost 9 in 10 people, so there's nothing left for a combiner to fix."

### 2:05–2:45 · Model Details and the cutoff slider
**[DO: click Model Details. Slowly drag the cutoff slider from 0.50 down to 0.30, then up to 0.70]**
"The model gives each person a risk score, and the cutoff decides who we flag. At 0.5 we catch about 81 percent of diabetics. If I lower it to 0.3, we catch about 93 percent, but precision drops, so more healthy people get flagged. At 0.7 it's the opposite. Watch the confusion matrix and the curve change. Picking the cutoff is really a policy choice."

### 2:45–3:10 · Filters
**[DO: set cutoff back to 0.50. In the sidebar, pick only NHIS, then put BRFSS back]**
"The sidebar filters by survey and year. Here's NHIS only. The scores stay about the same, so the model works on both surveys."

### 3:10–3:35 · Try a Prediction + close
**[DO: click Try a Prediction. Tick "high blood pressure" and "takes blood pressure medicine", raise BMI to 38, set general health to 4]**
"Finally, you can enter answers and get a risk score. Turning on high blood pressure, medication and a higher BMI pushes the risk up past the cutoff. Our main takeaways: more data helped, combining similar models didn't, and diabetes is rising across every age group. Thanks for watching."

---
**Total:** about 3 min 35 s. If you run long, cut the Filters part.
