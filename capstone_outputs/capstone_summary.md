## Answers to the key business questions

Full-data tests use 132,448 synthetic patients; models and the agent are scored on held-out patients. Research only.

| Question | Answer | What it means |
|---|---|---|
| **Q1** | Yes. Kruskal-Wallis H=123,689 (p <0.001); pathology explains 94% of the variance. Means run from Larygospasm 4.5 to Pneumonia 35.9. | Interview length is driven almost entirely by the condition. |
| **Q2** | Yes, moderately. Spearman rho=0.62; each binary symptom goes with about 1.63 more recorded items (R squared 0.38). | Partly built in, because question_count contains the binary items; against the non-binary items rho is 0.28. |
| **Q3** | Statistically yes, practically small. Cramer's V is 0.03 for sex and 0.12 for age. After adjusting for pathology, males have 0.16 fewer items and each decade of age adds 0.007. | Demographics shift which conditions occur, not how long a given condition takes to record. |
| **Q4** | Poorly calibrated. Mean top probability is 0.31, yet the top diagnosis equals PATHOLOGY in 73% of cases (ECE 0.43, AUC 0.55); only probabilities of 0.8 or more are reliable (98.6% correct). | top_diag_prob is a property of the rule-based differential, not a confidence score. |
| **Q5** | Yes, partly. With safe features complexity R squared=0.40 and high-complexity AUC=0.80; pathology top-1 37% (baseline 6.5%), top-5 73%. | Leaky features inflate complexity to R squared=0.80, so they must not be used. |

**Question agent (synthetic data).** The information-gain agent needed 4.9 questions on average to reach 90% confidence (most-frequent-first 19.3, random 20.1) with top-1 97.6% and top-5 99.9%. Differential recall is 0.43 (all-evidence reference 0.45).

### Recommendations
1. Investigate the longest interviews first (Pneumonia 35.9, Anaphylaxis 34.5, HIV (initial infection) 32.9, Acute pulmonary edema 30.2, Influenza 29.1); they dominate interview length.
2. Use only start-of-interview features (age, sex, initial evidence) in predictive baselines; keep binary_symptom_count and top_diag_prob out of them.
3. Pilot adaptive questioning on complete DDXPlus evidence: the information-gain agent reached 90% confidence in 4.9 questions versus 19.3 for fixed order.
4. Improve the differential before using it: recall is 0.43; train a differential model and recalibrate probabilities.
5. Before any clinical claim, validate on real clinical data and review safety, calibration and subgroup behaviour. Research only.
