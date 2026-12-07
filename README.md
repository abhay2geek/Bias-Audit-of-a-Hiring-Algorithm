# Bias Audit of a Hiring Model with AIF360 and SHAP

**Case Study 5**: auditing a recruitment-decision model for gender bias, applying two bias-mitigation techniques, and explaining the model's decisions.

Notebook: `CaseStudy5.ipynb`

---

## Overview

This case study audits a logistic regression model that predicts whether a candidate should be hired (`Should-hire`). The protected attribute is **gender**. It is excluded from the model's inputs, so the audit tests whether the model is still biased even when it never sees gender directly.

The notebook follows this workflow:

1. Load and inspect the recruitment dataset.
2. Train a baseline model without the protected attribute.
3. Measure fairness (demographic parity, TPR and FPR differences).
4. Mitigate bias with **Reweighing** (pre-processing).
5. Mitigate bias with **Equalized Odds Post-processing**.
6. Explain the model's predictions with **SHAP**.
7. Compare accuracy across the original, reweighed and post-processed models.

---

## Dataset

| Item | Detail |
|---|---|
| File | `2025-fairness-recruitment-dataset.csv` |
| Rows | 225 candidates |
| Input features | `testresult(feature)`, `livesnear(feature)` |
| Target | `Should-hire(target)` (1 = hire, 0 = do not hire) |
| Protected attribute | `Gender(feature,sensitive)`, encoded as male = 1 (privileged) and female = 0 (unprivileged) |

**Class balance:** 150 not hired / 75 hired.
**Gender balance:** 150 male / 75 female.

> The CSV must be in the same folder as the notebook for it to run.

**Data split:** 60% train / 20% validation / 20% test. The split is stratified on label and gender together so every group is represented in each split.

---

## Methods

### Baseline model
Logistic regression trained on `testresult` and `livesnear`. Gender is not an input feature.

### Fairness metrics
| Metric | How it is computed | Ideal value |
|---|---|---|
| Demographic parity difference | approval rate (female) − approval rate (male) | 0 |
| TPR difference | true positive rate (female) − true positive rate (male) | 0 |
| FPR difference | false positive rate (female) − false positive rate (male) | 0 |

### Bias mitigation
- **Reweighing** (AIF360, Kamiran & Calders) assigns each training row a weight so that gender and the label are statistically independent in the weighted data. No rows are removed or relabeled. The model is then retrained with these sample weights.
- **Equalized Odds Post-processing** (AIF360, Hardt, Price & Srebro) learns adjusted decision rules from validation-set predictions so that TPR and FPR are equalized across groups. It is applied to the baseline model's test predictions without retraining the model.

### Explainability
**SHAP** is applied to the reweighed model. A global bar plot shows overall feature importance, and a waterfall plot explains an individual prediction.

---

## Results

| Model | Test accuracy |
|---|---|
| Baseline | 0.7556 |
| Reweighing | 0.7556 |
| Equalized Odds Post-processing | 0.7333 |

**Baseline fairness (test set):**

| Metric | Value |
|---|---|
| Demographic parity difference | 0.100 |
| TPR difference | 0.583 |
| FPR difference | 0.056 |

Post-processing cost about 2 percentage points of accuracy in exchange for equalized error rates, which is the typical accuracy and fairness trade-off.

*Fairness metrics for the reweighed and post-processed models are not reported yet. Add them to complete the before and after comparison.*

---

## Limitations

- **Small dataset.** With 225 rows the test set has only about 45 candidates, and each gender and label subgroup is very small. Differences such as the 0.583 TPR gap can be driven largely by chance and should be treated as indicative rather than conclusive.
- **Only one protected attribute** (gender) is audited. Age is also present in the data but is not analyzed.
- **Only two input features**, so the model is simple and its accuracy is limited.
- **Demographic parity and equalized odds cannot generally both be satisfied.** Choosing which to prioritize is a policy decision, not only a modeling one.

---

## How to Run

1. Place `CaseStudy5.ipynb` and `2025-fairness-recruitment-dataset.csv` in the same folder.
2. Install the dependencies:
   ```bash
   pip install aif360 shap pandas numpy scikit-learn matplotlib
   ```
3. Open the notebook in Jupyter or Google Colab and run all cells from top to bottom.

Python 3.9 or later is recommended. AIF360 may print warnings about optional packages (`fairlearn`, `inFairness`). These can be ignored because they are not used here.

---

## Libraries Used

| Library | Purpose |
|---|---|
| pandas, numpy | data handling |
| scikit-learn | model training, train/test split, accuracy |
| AIF360 | `BinaryLabelDataset`, `Reweighing`, `EqOddsPostprocessing` |
| SHAP | model explanation |
| matplotlib | plotting |

---

## References

- Kamiran, F. & Calders, T. (2012). *Data preprocessing techniques for classification without discrimination.*
- Hardt, M., Price, E. & Srebro, N. (2016). *Equality of opportunity in supervised learning.*
- Bellamy et al. (2018). *AI Fairness 360: An extensible toolkit for detecting, understanding, and mitigating unwanted algorithmic bias.*
- Lundberg, S. & Lee, S.-I. (2017). *A unified approach to interpreting model predictions* (SHAP).
