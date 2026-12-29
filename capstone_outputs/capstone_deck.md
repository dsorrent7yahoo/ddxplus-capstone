---
marp: true
paginate: true
---

# DDXPlus Medical AI Capstone

Can start-of-interview information predict interview length and guide adaptive questioning?

*Research only: synthetic data, no clinical claims.*

---

## Business question

Decision-maker: the development team.

- Which cases need long interviews?
- Can an agent ask fewer, better questions?

---

## Data

- 132,448 synthetic patients, 49 pathologies, 223 evidence questions
- Profiled CSV joined to the full DDXPlus validation split; provenance verified
- question_count = recorded evidence items

---

## Cleaning and audit

- No missing values; 75 duplicate patients in the full file
- Label imbalance 309x: stratified splits
- Leakage: question_count, binary_symptom_count and top_diag_prob are derived from the full evidence

---

## Statistical tests

- Q1 pathology effect: eta2=0.94
- Q2 symptoms vs items: rho=0.62
- Q3 demographics: small (V=0.03 sex, 0.12 age)
- Q4 top probability: ECE 0.43

---

## Charts

![w:420](chart_question_count_by_pathology.png) ![w:380](chart_symptoms_vs_question_count.png) ![w:380](chart_calibration.png)

---

## Models (held-out) and question agent

- Complexity R2 0.40, AUC 0.80 with safe features; leaky features give R2 0.80 (do not use)
- Pathology top-1 37%, top-5 73%
- The information-gain agent needed 4.9 questions on average to reach 90% confidence (most-frequent-first 19.3, random 20.1) with top-1 97.6% and top-5 99.9%. Differential recall is 0.43 (all-evidence reference 0.45).

![w:620](chart_agent_policies.png)

---

## Interpretation

- Condition drives interview length; demographics barely matter
- top_diag_prob is not a confidence score
- Info-gain questioning is far more efficient than fixed order on synthetic data

---

## Recommendations

1. Investigate the longest interviews first (Pneumonia 35.9, Anaphylaxis 34.5, HIV (initial infection) 32.9, Acute pulmonary edema 30.2, Influenza 29.1); they dominate interview length.
2. Use only start-of-interview features (age, sex, initial evidence) in predictive baselines; keep binary_symptom_count and top_diag_prob out of them.
3. Pilot adaptive questioning on complete DDXPlus evidence: the information-gain agent reached 90% confidence in 4.9 questions versus 19.3 for fixed order.
4. Improve the differential before using it: recall is 0.43; train a differential model and recalibrate probabilities.
5. Before any clinical claim, validate on real clinical data and review safety, calibration and subgroup behaviour. Research only.

---

## Next steps

- Train and calibrate a differential model
- Persist sessions behind FastAPI endpoints and connect the dashboard
- Add subgroup and safety evaluation on real data before any clinical use
