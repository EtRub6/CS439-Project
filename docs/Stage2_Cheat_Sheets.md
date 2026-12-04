# Stage 2 Presentation: Split and Cheat Sheets

Dec 4, 2026 · Group 70

Group 70 presents 11 slides in 8 minutes: Laksh takes the data half (slides 1 to 5), Ethan takes the results half (slides 6 to 11). Each cheat sheet is a 5-minute read.

## The split

Each of you follows up on your own Stage 1 slides. Laksh presented the data side in Stage 1 (dataset, size, statistics, flowchart, algorithms), so he presents the data side now. Ethan presented the plan side (evaluation, visualizations, dashboard mock-up, findings, future work), so he presents the results now.

| Slide | Title | Presenter | Follows up on Stage 1 | Time |
| --- | --- | --- | --- | --- |
| 1 | Predicting Diabetes with Ensemble Methods | Laksh | Title | 0:15 |
| 2 | New, Bigger Dataset | Laksh | Dataset Description, Size of the Dataset | 0:45 |
| 3 | The Data | Laksh | Snapshots, Frequency Counts / Histograms / Pair Plots | 0:45 |
| 4 | Exploring the Data: Outliers, PCA, K-Means | Laksh | Z-Score Distributions, Exploration Algorithms | 1:15 |
| 5 | What We Did | Laksh | Data Transformations Flowchart, Exploration Algorithms | 1:00 |
| 6 | Results: Model Comparison | Ethan | Visualization Samples | 1:00 |
| 7 | Why Accuracy Is Misleading | Ethan | Evaluation Techniques | 1:00 |
| 8 | What Predicts Diabetes | Ethan | Interesting Findings | 0:45 |
| 9 | Dashboard (Streamlit) | Ethan | Dashboard Mock-up | 1:00 |
| 10 | Conclusions and Next Steps | Ethan | Deliverables, Future Work | 0:30 |
| 11 | References | Ethan | References | 0:05 |

**The big change since Stage 1 (both should know it):** in Stage 1 we planned the Wisconsin breast cancer data (569 tumors) and 3 models. After the feedback that the data was too small, we switched to the CDC diabetes survey (253,680 people) and added 2 models: logistic regression as a baseline and gradient boosting, which Ethan's Stage 1 Future Work slide had listed. Everything else (tree models, the 80/20 split, 5-fold cross-validation, recall as the key metric, the Streamlit dashboard) is what we promised.

**Handoff (end of slide 5):** Laksh: "...and Ethan will show what we found." Ethan: "Thanks. In Stage 1 I showed sample charts from a quick test; now here are the real results."

**Before you go up:** start the dashboard about 5 minutes early on Ethan's laptop (`.\.venv\Scripts\python.exe -m streamlit run app.py` in the project folder) in case there's time for a 30-second live demo on slide 9.

## Laksh's cheat sheet (slides 1 to 5)

In Stage 1 you presented the dataset, its size, snapshots, statistics, the flowchart and the exploration algorithms. Now you follow up on each: the new dataset, what the statistics and exploration methods showed, and how the flowchart turned into the real pipeline. Ethan then covers which model won.

### Numbers to know

| What | Number |
| --- | --- |
| Old dataset (Stage 1, too small) | 569 rows |
| New dataset: people in the CDC survey | 253,680 |
| After removing duplicate rows | 229,474 (24,206 removed) |
| Features (survey answers per person) | 21 |
| People with diabetes or prediabetes | 15.3% |
| Training / test split | 80% (183,579) / 20% (45,895) |
| People with BMI 50+ (outliers) | 2,547, and 33% of them have diabetes |
| K-Means groups | healthier: 10% diabetes; less healthy: 32% |
| PCA, 2 components | keep 24% of the information |

### What to say

1. **Title (15 s):** "We're Group 70, Laksh and Ethan. Our project is predicting diabetes with ensemble methods."
2. **New, bigger dataset (45 s):** "In Stage 1 I showed you the Wisconsin breast cancer dataset: 569 tumors. The feedback was that it was too small, so we switched to the CDC's diabetes health survey: 253,680 people, 21 health and lifestyle answers each. Our question: can survey answers predict diabetes, and do ensemble methods beat a single decision tree?"
3. **The data (45 s):** "Same statistics as Stage 1, on the new data. Only 15% of people have diabetes, so the data is imbalanced. We removed about 24,000 duplicate rows; there were no missing values. The histograms show people with diabetes have higher BMI, are older, rate their health worse and have lower income."
4. **Exploring the data (1 min 15 s):**
   - Outliers: "In Stage 1 we listed z-scores, PCA and K-Means as our exploration methods; here's what they found. Z-scores flagged 2,547 people with BMI over 50. A third of them have diabetes, so we kept them: they're real people, not errors."
   - PCA: "PCA squeezes all 21 features into 2 so we can plot everyone. Diabetics shift toward the poor-health side."
   - K-Means: "K-Means grouped people without seeing the diabetes label, and it still found a less-healthy group with 32% diabetes versus 10%."
5. **What we did (1 min):** "This is our Stage 1 flowchart, finished. We split the data 80/20, keeping the same diabetes rate in both parts. Because only 15% have diabetes, we used balanced class weights, so missing a diabetic counts more. We trained five models: logistic regression as a simple baseline, a single decision tree, random forest, which is bagging, and AdaBoost and gradient boosting, which are boosting. The Stage 1 algorithms slide had three of these; we added logistic regression and gradient boosting. We tested on the 20% the models never saw, and with 5-fold cross-validation. Ethan will show what we found."

### Terms in one line each

- **Imbalanced:** one answer is much rarer than the other (15% vs. 85%).
- **Z-score:** how many standard deviations a value is from the average; beyond 3 = outlier.
- **PCA:** squeezes many columns into 2 so you can plot them.
- **K-Means:** splits people into k groups of similar people without using the labels.
- **Stratified split:** the train and test parts keep the same diabetes rate.
- **Balanced class weights:** each diabetic counts about 5.5 times as much during training, so the model doesn't just say "no".
- **Bagging:** many independent trees vote. **Boosting:** trees in a chain, each fixing the last one's mistakes.
- **5-fold cross-validation:** train and test 5 times on different slices, then average.

### Questions you should take

- **"Why remove duplicates?"** "So the same row can't land in both training and test and make the score look better than it is."
- **"Why keep the outliers?"** "They're real people, a third of them have diabetes, and tree models aren't thrown off by extreme values."
- **"Why does PCA only keep 24%?"** "The features are mostly separate yes/no answers that don't compress well. We used PCA only to visualize, not to train."
- **"Why k = 2?"** "To see if the data naturally splits into healthier and less-healthy groups without labels. It does."

## Ethan's cheat sheet (slides 6 to 11)

In Stage 1 you presented the project description, Gantt chart, visualization samples, dashboard mock-up, evaluation techniques, interesting findings, deliverables, future work and references. Now you follow up on each: the real results instead of sample charts, the evaluation in action, the real findings, the working dashboard, and what's next.

### Numbers to know

| What | Number |
| --- | --- |
| Best model | Gradient Boosting |
| Its ROC-AUC | 0.816 (5-fold average); 0.819 on the test set |
| Its recall (diabetics caught) | 79.8% (5,598 of 7,019 in the test set) |
| Its precision (flags that are right) | 31.7% (about 1 in 3) |
| All five models' ROC-AUC | 0.802 (single tree) to 0.816 |
| "Always say no" accuracy | 84.7%, catches 0% of diabetics |
| Our models' accuracy | about 70% |
| Top predictors, in order | general health, BMI, age, high blood pressure, high cholesterol |
| Dashboard start time | about 2 s (models saved after the first run) |

### What to say

6. **Results (1 min):** "Thanks. In Stage 1 I showed sample charts from a quick test on the old data; now here are the real results. Gradient Boosting is best on both measures: 0.816 ROC-AUC and it catches 80% of people with diabetes. The ensembles beat the single decision tree, but all five models are close, between 0.80 and 0.82. Survey answers only carry so much information."
7. **Why accuracy is misleading (1 min):** "In Stage 1 I said recall would be our key metric, because missing a sick person is the worst error. With this data it matters even more: a model that always says 'no diabetes' gets 84.7% accuracy but catches nobody. That's why we score on recall and ROC-AUC instead. Our model catches 80% of diabetics, but only about a third of its flags are correct. For screening, where the next step is just a blood test, that's the right trade-off."
8. **What predicts diabetes (45 s):** "Our Stage 1 findings were on the old data; this is the new one. We shuffled each feature and measured how much the model got worse. General health, BMI, age and blood pressure matter most, the same signals Laksh showed in the exploration."
9. **Dashboard (1 min):** "In Stage 1 this was a mock-up; now it's a working app with the sliders and tabs we showed. It lets you pick a model and its settings, like the number of trees, and every chart updates. This is the Model Details tab: scores, confusion matrix and top features. There's also a tab where you enter someone's answers and get a risk score instantly. Trained models are saved, so the app starts in about 2 seconds." (If there's time, switch to the live app and move one slider.)
10. **Conclusions (30 s):** "To sum up: survey answers predict diabetes reasonably well; ensembles help a little; with imbalanced data accuracy isn't enough, recall is what matters. From our Stage 1 future work, we already added gradient boosting. Next, we'll tune the settings, pick a screening cutoff and polish the dashboard for the final."
11. **References (5 s):** "Our references are here. Thank you, any questions?"

### Terms in one line each

- **Recall:** of all real diabetics, the share we caught (79.8%).
- **Precision:** when the model says diabetes, how often it's right (31.7%).
- **ROC-AUC:** how well the model ranks diabetics above non-diabetics; 0.5 = coin flip, 1 = perfect.
- **Confusion matrix:** 2×2 table of right and wrong yes/no guesses.
- **Gradient Boosting:** trees in a chain, each one predicting the error that's left over.
- **Permutation importance:** shuffle one column, see how much the score drops.
- **Risk score:** the model's 0 to 1 probability; relative, not a real-world chance, because of the balanced weights.

### Questions you should take

- **"Why is accuracy only about 70%?"** "We tuned for catching diabetics, not accuracy. Maximizing accuracy just means always saying no."
- **"Why are the models so close?"** "Survey answers can't see blood sugar; no model can find signal that isn't in the data."
- **"How do you know it's not luck?"** "5-fold cross-validation: the score only varied by about 0.002."
- **"Why 0.819 in the app but 0.816 on the slide?"** "0.819 is the single test set; 0.816 is the 5-fold average."
- **"Why Gradient Boosting over Random Forest?"** "Slightly better on both scores and about 3 times faster to train."
- **"What does the risk score mean?"** "Higher means riskier. Because we used balanced weights, it isn't a real-world probability."

## Both of you: the project in 30 seconds

If either of you gets a question outside your half, this is enough to answer it.

> We trained five models to predict diabetes from 21 answers on the CDC's 2015 health survey (229,474 people after removing duplicates). Only 15% have diabetes, so we used balanced class weights and judged models on recall and ROC-AUC instead of accuracy. Gradient Boosting won: ROC-AUC 0.816 and it catches 80% of diabetics. The ensembles (random forest, AdaBoost, gradient boosting) beat a single decision tree, but only by a little, because survey answers only carry so much signal. The strongest predictors are general health, BMI, age and blood pressure.

**Shared answers:**

- **"What's the difference between bagging and boosting?"** "Bagging is many independent trees that vote, like random forest. Boosting builds trees in a chain, each one fixing the previous ones' mistakes, like AdaBoost and gradient boosting."
- **"Why did you switch datasets?"** "Feedback after Stage 1 was that 569 rows was too small. The CDC survey is about 400 times bigger, and the plan stayed the same."
- **"Who did what?"** Same as Stage 1: Laksh, the data side (dataset, statistics, exploration). Ethan, the plan and results side (evaluation, models, dashboard). Both: the slides and the reports.
- **Anything you don't know:** "Good question. We'll look into that for the final report."
