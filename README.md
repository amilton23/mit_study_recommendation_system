# Predicting Lead Conversion in Online Education: A Comparative Study of Decision Tree-Based Models for Recommendation Systems

> **MIT IDSS 2025 — Data Science Course**
> Hypothesis Testing and Classification Module

> Author: Amilton | June 2025

---

## Abstract

The rapid expansion of the EdTech industry — projected to reach \$286.62 billion by 2023 with a CAGR of 10.26% — has intensified competition among online education providers. For early-stage startups, efficiently allocating sales and marketing resources toward leads most likely to convert is a critical operational challenge. This study applies decision tree-based machine learning models to predict lead-to-customer conversion for **ExtraaLearn**, an emerging EdTech company. Using a dataset of 4,612 leads with 15 attributes spanning demographic, behavioral, and marketing-channel features, we compare **LightGBM** and **Random Forest Classifier** performance. Both models are optimized through **Bayesian hyperparameter tuning** (Optuna). The best-performing LightGBM model achieves **88.62% accuracy** during validation, with `time_spent_on_website`, `first_interaction`, and `profile_completed` emerging as the most discriminative features. We provide actionable business recommendations grounded in model explainability.

**Keywords:** *lead conversion prediction, decision trees, LightGBM, Random Forest, Bayesian optimization, EdTech, recommendation systems*

---

## 1. Introduction

### 1.1 Context

The modern era of online education has undergone unprecedented growth, particularly accelerated by the COVID-19 pandemic. This surge has attracted numerous new entrants into the EdTech space, increasing competition for customer acquisition. Digital marketing channels — social media, search engines, educational forums — generate large volumes of leads, but only a fraction convert to paying customers.

**ExtraaLearn** is an early-stage EdTech startup offering programs on cutting-edge technologies to students and professionals seeking to upskill or reskill. Like many startups, it faces a resource allocation problem: with a growing pipeline of leads, the sales team must decide which prospects deserve priority outreach.

### 1.2 Problem Statement

The lead conversion funnel at ExtraaLearn follows a typical EdTech acquisition pipeline:

1. A potential customer encounters the brand through marketing channels (print media, digital ads, referrals, educational forums).
2. The customer browses the website or mobile application and optionally downloads a brochure.
3. The customer engages via email or phone for additional information.
4. The company nurtures the lead through follow-up communications.
5. The lead either converts to a paid customer or churns.

With a baseline conversion rate of approximately **29.86%**, the company risks wasting resources on low-probability leads while potentially neglecting high-intent prospects. A predictive model can systematically score leads, enabling data-driven prioritization.

### 1.3 Connection to Recommendation Systems

This study is conducted within the broader framework of **decision tree models for recommendation systems**, as part of the MIT IDSS 2025 Data Science Course. Lead conversion prediction shares structural similarities with recommendation systems: both tasks involve classifying entities (leads, items) based on behavioral and contextual features to optimize a downstream objective (conversion, engagement). Decision tree ensembles — particularly gradient-boosted trees — are widely used in production recommendation pipelines for their interpretability and strong performance on tabular data.

---

## 2. Objectives

The primary objectives of this study are:

1. **Build and compare ML models** to identify which leads are more likely to convert to paid customers, using decision tree-based approaches.
2. **Identify the key factors** driving the lead conversion process through feature importance analysis.
3. **Create a behavioral profile** of leads likely to convert, enabling customer segmentation and targeted marketing.
4. **Optimize model performance** through systematic hyperparameter tuning using Bayesian optimization.

---

## 3. Methodology

### 3.1 Dataset Description

The dataset comprises **4,612 lead records** with 15 attributes, sourced from ExtraaLearn's CRM system. There are **no missing values** across any column, making this a clean dataset suitable for direct modeling.

| Feature | Type | Description |
|---|---|---|
| `ID` | Categorical | Unique lead identifier |
| `age` | Numerical | Age of the lead |
| `current_occupation` | Categorical | Professional, Unemployed, or Student |
| `first_interaction` | Categorical | Initial touchpoint: Website or Mobile App |
| `profile_completed` | Categorical | Profile completion level: Low (0–50%), Medium (50–75%), High (75–100%) |
| `website_visits` | Numerical | Total number of website visits |
| `time_spent_on_website` | Numerical | Cumulative time spent on the website (seconds) |
| `page_views_per_visit` | Numerical | Average pages viewed per visit |
| `last_activity` | Categorical | Last interaction type: Website, Email, or Phone Activity |
| `print_media_type1` | Binary | Saw newspaper advertisement (Yes/No) |
| `print_media_type2` | Binary | Saw magazine advertisement (Yes/No) |
| `digital_media` | Binary | Saw digital platform advertisement (Yes/No) |
| `educational_channels` | Binary | Discovered via educational forums/channels (Yes/No) |
| `referral` | Binary | Heard about ExtraaLearn through referral (Yes/No) |
| `status` | Binary | **Target variable** — Converted (1) or Not Converted (0) |

**Descriptive statistics:**

| Statistic | `age` | `website_visits` | `time_spent_on_website` | `page_views_per_visit` | `status` |
|---|---|---|---|---|---|
| Mean | 46.20 | 3.57 | 724.01 | 3.03 | 0.30 |
| Std Dev | 13.16 | 2.83 | 743.83 | 1.97 | 0.46 |
| Min | 18 | 0 | 0 | 0 | 0 |
| Median | 51 | 3 | 376 | 2.79 | 0 |
| Max | 63 | 30 | 2,537 | 18.43 | 1 |

### 3.2 Exploratory Data Analysis

Key findings from the EDA phase:

- **Occupation effect:** Professionals constitute the largest segment and exhibit the highest absolute conversion volume. Students are underrepresented and convert at low rates. Unemployed leads show a conversion *proportion* comparable to professionals despite smaller population size.
- **First interaction channel:** Leads arriving via the website convert at higher rates than those arriving via the mobile app, suggesting that website-based first impressions are more effective.
- **Marketing channel effectiveness:** Educational channels yield the highest conversion rate at **14.31%**, followed by digital media (12.20%), print media type 1 (11.55%), print media type 2 (5.45%), and referral (4.58%).
- **Profile completion:** Leads with higher profile completion rates are proportionally more likely to convert, indicating that willingness to share information correlates with purchase intent.
- **Statistical tests:** Chi-squared analysis reveals a dependency between `referral` and `profile_completed` (p < 0.05). Pearson correlation shows low-to-moderate linear relationships between `status` and `time_spent_on_website` / `age`, confirming these features carry signal despite weak linearity — a scenario where tree-based models excel.

### 3.3 Data Preprocessing

Given the use of tree-based models, preprocessing was intentionally minimal:

1. **No missing value imputation** was required (zero nulls across all features).
2. **No outlier treatment** was applied — decision trees are inherently robust to outliers as they partition the feature space via threshold-based splits rather than distance metrics.
3. **Categorical encoding:** For LightGBM, categorical columns (`object` dtype) were converted to pandas `category` type, enabling LightGBM's native categorical variable handling without one-hot encoding. For Random Forest, **one-hot encoding** was applied to all categorical features.
4. **No feature removal** despite the chi-squared dependency between `referral` and `profile_completed` — tree-based models are not sensitive to multicollinearity, as each split considers one feature at a time.

### 3.4 Machine Learning Models

#### 3.4.1 LightGBM (Light Gradient Boosting Machine)

LightGBM is a gradient boosting framework that uses tree-based learning algorithms with histogram-based decision tree learning. It is designed for efficiency and scalability through:

- **Leaf-wise growth** (best-first) rather than level-wise growth, yielding lower loss at the cost of potential overfitting (controlled by `max_depth` and `min_data_in_leaf`).
- **Histogram-based feature bucketing**, which compresses continuous features into discrete bins, reducing memory usage and accelerating split-finding.
- **Native categorical feature support**, which avoids the dimensionality explosion of one-hot encoding by learning optimal categorical splits directly.

**Initial parameters:**
```
objective: binary
metric: binary_logloss
learning_rate: 0.1
num_leaves: 31
max_depth: -1 (unlimited)
min_data_in_leaf: 20
```

**Baseline accuracy: 86.67%** (precision: 0.90/0.79, recall: 0.92/0.75 for classes 0/1).

#### 3.4.2 Random Forest Classifier

Random Forest is a bagging ensemble method that constructs multiple independent decision trees on bootstrap samples of the training data and aggregates their predictions via majority voting. Key properties:

- **Variance reduction** through ensemble averaging, making it less prone to overfitting than individual trees.
- **Feature randomness** (`max_features`) at each split, which decorrelates individual trees and improves generalization.
- **Impurity-based feature importance**, which measures the total reduction in Gini impurity contributed by each feature across all trees.

**One-hot encoding was required** for Random Forest, as scikit-learn's implementation does not natively support categorical features.

### 3.5 Hyperparameter Optimization with Optuna

Both models were optimized using **Optuna**, a Bayesian optimization framework that employs Tree-structured Parzen Estimators (TPE) to efficiently search the hyperparameter space. Unlike grid search (exhaustive) or random search (uniform sampling), TPE models the conditional probability P(hyperparameters | score) and iteratively proposes configurations likely to improve performance.

#### LightGBM search space:

| Hyperparameter | Range | Best Value |
|---|---|---|
| `num_leaves` | [20, 50] | 38 |
| `max_depth` | [3, 12] | 7 |
| `learning_rate` | [0.01, 0.1] | 0.0347 |
| `min_data_in_leaf` | [10, 50] | 22 |
| `feature_fraction` | [0.5, 1.0] | 0.920 |
| `bagging_fraction` | [0.5, 1.0] | 0.969 |
| `bagging_freq` | [1, 10] | 9 |

**Optuna best validation accuracy: 88.62%** (100 trials).

#### Random Forest search space:

| Hyperparameter | Range | Best Value |
|---|---|---|
| `n_estimators` | [50, 300] | 274 |
| `max_depth` | [5, 30] | 10 |
| `min_samples_split` | [2, 10] | 9 |
| `min_samples_leaf` | [1, 10] | 5 |
| `max_features` | {sqrt, log2} | sqrt |
| `bootstrap` | {True, False} | False |

**Optuna best cross-validated accuracy: 87.14%** (50 trials).

### 3.6 Evaluation Framework

- **Train/test split:** 80/20 with stratification on the target variable to preserve class balance.
- **Metrics:** Accuracy, precision, recall, F1-score (per-class and weighted), and feature importance (gain for LightGBM, impurity-based for Random Forest).
- **Random state:** Fixed across all experiments for reproducibility.

---

## 4. Results

### 4.1 Model Performance Comparison

| Model | Accuracy | Macro F1 | Weighted F1 | Best Optuna Accuracy |
|---|---|---|---|---|
| LightGBM (baseline) | 86.67% | 84% | 87% | — |
| **LightGBM (Optuna-tuned)** | **86.89%** | **84%** | **87%** | **88.62%** |
| Random Forest (baseline) | — | — | — | — |
| Random Forest (Optuna-tuned) | 87.22% | 84% | 87% | 87.14% |

Both models achieve comparable weighted performance (~87% accuracy, ~84% macro F1). The tuned LightGBM reaches the highest single-trial validation accuracy at **88.62%** during Optuna search. The tuned Random Forest achieves a marginally higher test-set accuracy (87.22% vs. 86.89%), suggesting better generalization on this particular split.

**Key observation:** The class-1 (converted) recall remains at **0.75** for both models, indicating a systematic difficulty in capturing approximately 25% of converting leads. This is expected given the class imbalance (~70/30 split) and suggests that some converting leads exhibit behavioral patterns indistinguishable from non-converting ones.

### 4.2 Feature Importance

Both models converge on the same top features, reinforcing confidence in their predictive relevance:

| Rank | Feature | LightGBM (gain) | Random Forest (impurity) |
|---|---|---|---|
| 1 | `time_spent_on_website` | 11,371.3 | 0.2959 |
| 2 | `first_interaction` (Website) | 9,510.7 | 0.2816 |
| 3 | `profile_completed` (Medium) | 7,877.x | 0.1xx |
| 4–7 | `last_activity`, `age`, `website_visits`, `page_views_per_visit` | — | — |

### 4.3 Decision Tree Interpretability

The Random Forest's internal tree structure reveals interpretable decision rules:

- **High-intent leads:** `time_spent_on_website > 455.5` → conversion probability of **0.995**. These leads almost certainly convert and should receive immediate outreach.
- **Conditional leads:** `time_spent_on_website ≤ 455.5` requires additional qualifying signals — recent `last_activity`, completed profile (`profile_completed > 0.5`), and demographic fit (`age`, `current_occupation`).
- **Engagement signals:** Lower `last_activity` values (more recent interactions) combined with moderate website time create viable conversion paths when supported by profile completeness and occupation.

### 4.4 Exploratory Insights Summary

| Insight | Evidence |
|---|---|
| Website-first leads convert more than app-first leads | EDA countplot, confirmed by feature importance |
| Educational channels are the highest-converting acquisition source (14.31%) | Conversion rate analysis by channel |
| Profile completion signals purchase intent | Chi-squared dependency with `referral`; tree splits on `profile_completed` |
| Professionals are the largest converting segment | Occupation-stratified analysis |
| Time on website is the single strongest predictor | Top feature in both models |

---

## 5. Conclusion

This study demonstrates that decision tree-based models — specifically LightGBM and Random Forest — are effective tools for lead conversion prediction in the EdTech domain. Both models achieve approximately **87% test accuracy** and **88.6% peak validation accuracy**, with high precision for the majority class (non-converted) and moderate recall for the minority class (converted).

The three most predictive features — **time spent on website**, **first interaction channel**, and **profile completion level** — provide actionable signals that extend beyond the model itself:

- **Time on website** serves as a proxy for engagement depth: leads investing more time are evaluating the program seriously.
- **Website as first touchpoint** suggests that the web experience creates a stronger initial impression than the mobile app.
- **Profile completion** reflects the lead's willingness to invest effort, which correlates with purchase intent.

The Bayesian optimization approach (Optuna) proved effective, improving LightGBM's validation accuracy from 86.67% to 88.62% by discovering a configuration with lower learning rate (0.035), constrained tree depth (7), and aggressive bagging — a combination that reduces overfitting while maintaining discriminative power.

From a methodological standpoint, the study confirms that tree-based ensembles are well-suited for lead scoring tasks: they handle mixed data types natively, are robust to outliers and multicollinearity, require minimal preprocessing, and produce interpretable decision rules that stakeholders can act upon.

---

## 6. Next Steps

### 6.1 Immediate Actions (Post-Deployment)

- **Lead scoring pipeline:** Deploy the tuned LightGBM model to score incoming leads in real-time, enabling the sales team to prioritize outreach by conversion probability.
- **Customer segmentation:** Use model-derived rules to create operational segments:
  - *High-intent leads* (high website time + complete profile) → immediate sales contact.
  - *Nurture leads* (moderate engagement + partial profile) → automated email drip campaigns.
  - *Low-probability leads* → low-touch automated engagement.

### 6.2 Engagement Optimization

- **Increase time on website:** Invest in interactive content (program previews, alumni testimonials, cost calculators) to deepen engagement and push leads past the ~455-second conversion threshold.
- **Encourage profile completion:** Implement progressive profiling with gamification elements (e.g., "Your profile is 70% complete — unlock a free course preview!").
- **Re-engagement automation:** Define trigger-based workflows for leads with high `last_activity` values (inactive users), targeting them with personalized re-engagement campaigns.

### 6.3 Model Improvements

- **Address class imbalance:** Apply SMOTE, class weighting, or threshold adjustment to improve recall on the minority (converted) class — currently at 75%.
- **Feature engineering:** Create interaction features (e.g., `time_per_visit = time_spent_on_website / website_visits`) and temporal features if sequential data becomes available.
- **Model stacking:** Combine LightGBM and Random Forest predictions via a meta-learner to potentially exceed individual model performance.
- **Cross-validation:** Replace the single train/test split with k-fold stratified cross-validation for more robust performance estimation.
- **A/B testing:** Validate model-based lead prioritization against the current process through a controlled experiment measuring conversion rate and revenue per lead.

### 6.4 Channel Strategy

- **Double down on educational channels** (14.31% conversion rate) as the highest-performing acquisition source.
- **Improve website experience** over mobile app, given the stronger first-interaction conversion signal.
- **Personalize marketing** by `age` and `current_occupation` segments, as the tree structure reveals these features modulate conversion paths.

---

## Repository Structure

```
.
├── README.md                                      # This document
├── LICENSE                                        # MIT License
└── notebooks/
    ├── Potential Customers Prediction.ipynb       # Jupyter notebook (source)
    └── Potential Customers Prediction.html        # Exported notebook (HTML)
```

## Technologies

- **Python** — pandas, numpy, scikit-learn, LightGBM, Optuna, matplotlib, seaborn
- **Jupyter Notebook** — Interactive analysis and experimentation
- **Optuna** — Bayesian hyperparameter optimization (TPE sampler)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

*If graphify saved you time, consider supporting it: https://github.com/sponsors/safishamsi*
