# InsuraLens AI 2.0 — Medical Insurance Cost Analytics

**New:** The original mini-project has been extended into a complete local web application. The original dataset, notebook, model outputs, graphs and CLI predictor are preserved.

![InsuraLens dashboard](v2/dashboard-preview.png)

## Launch the upgraded application (Windows)

1. Download or clone this repository.
2. Install Python 3.12 or 3.13 if needed.
3. Double-click **START-INSURALENS.bat**. On first run it installs pinned dependencies and trains a model locally. Keep the terminal open.
4. Open http://127.0.0.1:8000 if the browser does not open automatically.

No AWS, API keys, login or paid APIs are required. Internet access is needed only for first-time package installation. The built frontend is included; Node.js is needed only if rebuilding the frontend.

Read [v2 documentation](v2/README.md) and [verification results](v2/TEST-RESULTS.md) for methods, setup, validation and limitations.

---

## Original V1 project documentation (preserved)

# Medical Insurance Cost Analysis & Prediction

## Project Overview

This project explores medical insurance charges and trains regression models to estimate charges from demographic, lifestyle, and insurance-related features. It is an analytical cost-estimation project, not a medical diagnosis or clinical prediction system.

## Objectives

- Analyze medical insurance charge patterns
- Perform exploratory data analysis
- Identify relationships among customer characteristics and charges
- Engineer interpretable features and prepare a leakage-aware preprocessing pipeline
- Train regression models and compare held-out performance
- Select a model using objective test-set metrics
- Summarize evidence-based business insights and recommendations

## Dataset

The original `data/insurance.csv` contains **1,338 records** and seven columns: `age`, `sex`, `bmi`, `children`, `smoker`, `region`, and `charges`. Phase 2 quality checks produced `data/insurance_cleaned.csv` with **1,337 usable records**. The original dataset remains in the repository; Phase 3 onward uses the cleaned dataset.

## Technologies Used

The project requirements include Python packages for Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, and Jupyter Notebook.

## Project Workflow

1. Data loading and quality checks
2. Data cleaning and outlier review
3. Exploratory data analysis
4. Feature engineering and preprocessing
5. Fixed 80:20 train-test split and regression training (`random_state=42`)
6. Held-out model evaluation and selection
7. Business insights and cautious recommendations

## Exploratory Data Analysis

The notebook analyzes charge distributions; smoking status; age, BMI, children, sex, and region comparisons; numerical correlations; BMI-by-smoking patterns; and age groups. All findings describe associations in this dataset and do not establish causality.

Selected results include:

- Mean charges were **$32,050.23** for smokers (274 people) and **$8,440.66** for non-smokers (1,063 people).
- Age-charge correlation was **0.2983**; BMI-charge correlation was **0.1984**; children-charge correlation was **0.0674**.
- Regional mean charges ranged from **$12,346.94** in the southwest to **$14,735.41** in the southeast.
- Mean charges rose from **$9,115.28** for ages 18–29 to **$20,824.97** for ages 60+.

## Feature Engineering

Phase 4 preserved the original features and added:

- **BMI category:** Underweight, Normal, Overweight, or Obese using the specified BMI thresholds.
- **Age group:** 18–29, 30–39, 40–49, 50–59, or 60+.
- **BMI × smoker interaction:** BMI multiplied by a temporary yes/no smoker indicator. This is a candidate interaction, not evidence of causality or guaranteed model improvement.

Numerical features are standardized and categorical features are one-hot encoded. The preprocessing pipeline is fitted only on training data. The target `charges` is excluded from the input features.

## Machine Learning Models

- **Linear Regression:** Baseline regression model.
- **Polynomial Regression:** Degree-2 numerical polynomial features with categorical features encoded separately, to evaluate quadratic terms and pairwise numerical interactions.

Both models used the same 80:20 split with `random_state=42`. The test set was reserved for evaluation and was not used to fit preprocessing or models.

## Model Performance

| Model | Test MAE | Test RMSE | Test R² |
|------|---------:|----------:|--------:|
| Linear Regression | $2,832.63 | $4,551.72 | 0.887252 |
| Polynomial Regression (degree 2) | $2,815.95 | $4,567.23 | 0.886482 |

Linear Regression was selected because it achieved the lower test RMSE and higher test R². Polynomial Regression had slightly lower test MAE, but did not improve the primary selection criteria. These metrics describe one held-out split, not guaranteed performance for every customer.

## Key Business Insights

1. Smokers had higher observed mean charges than non-smokers: **$32,050.23** versus **$8,440.66**. This is an association, not proof of a causal effect.
2. Age had a positive association with charges (**r = 0.2983**), and mean charges increased across the reported age groups.
3. BMI had a weaker positive association with charges (**r = 0.1984**).
4. Regional averages differed; the southeast was highest (**$14,735.41**) and the southwest lowest (**$12,346.94**).
5. Children had a very weak linear association with charges (**r = 0.0674**); group averages were not monotonic.

## Business Recommendations

1. Use smoking patterns for supportive risk segmentation and consider voluntary wellness or customer-support initiatives; do not infer causality or set discriminatory pricing from this analysis alone.
2. Monitor age-band patterns and consider fair, evidence-based preventive or health-management support.
3. Pilot Linear Regression as a decision-support baseline, with professional actuarial review and monitoring of high-charge errors.

## Model Limitations

- Prediction errors and residual spread increase at higher charge levels. The selected model's mean residual in the top actual-charge decile was **+$2,228.77**, indicating average underprediction in that group.
- The largest selected-model error was approximately **$21,667.02** (actual **$32,734.19**, predicted **$11,067.16**).
- The available dataset has a limited set of predictors and represents one dataset and one train-test split.
- Observational relationships do not prove causation; predictions should support, not replace, actuarial judgment.

## Future Improvements

Potential future work includes adding relevant customer or medical variables, evaluating larger and more diverse datasets, cross-validation, bounded hyperparameter tuning, additional nonlinear models, improved review of high-cost cases, fairness and subgroup evaluation, and ongoing model monitoring. These improvements have not been implemented in this project.

## Project Outputs

- `data/insurance_cleaned.csv` — cleaned Phase 2 dataset
- `data/insurance_feature_engineered.csv` — human-readable Phase 4 dataset with engineered features
- `notebooks/medical_insurance_cost_analysis.ipynb` — staged analysis notebook
- `outputs/figures/` — 12 EDA and 6 model-evaluation plots
- `outputs/preprocessor.joblib` — fitted Phase 4 preprocessing transformer
- `outputs/models/linear_regression.joblib` — trained Linear Regression pipeline
- `outputs/models/polynomial_regression.joblib` — trained degree-2 Polynomial Regression pipeline
- `outputs/models/final_model.joblib` and `outputs/final_model_name.txt` — selected Linear Regression artifact and name
- `outputs/model_comparison.csv`, `outputs/residual_summary.csv`, `outputs/top_10_prediction_errors.csv` — Phase 6 evaluation tables
- `outputs/business_insights.csv`, `outputs/business_recommendations.csv` — Phase 7 business summaries

## How to Run

Run these commands from the project root in Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook
```

Open `notebooks/medical_insurance_cost_analysis.ipynb` and run cells sequentially to reproduce the project. Phase 5 cells train the models when intentionally rerun; Phase 6 evaluates saved models.

## Repository Structure

```text
Medical-Insurance-Cost-Analysis/
├── data/
│   ├── .gitkeep
│   ├── insurance.csv
│   ├── insurance_cleaned.csv
│   └── insurance_feature_engineered.csv
├── notebooks/
│   └── medical_insurance_cost_analysis.ipynb
├── outputs/
│   ├── figures/
│   │   ├── 01_charges_distribution.png
│   │   ├── 02_smoker_vs_charges.png
│   │   ├── 03_age_vs_charges.png
│   │   ├── 04_bmi_vs_charges.png
│   │   ├── 05_region_vs_charges.png
│   │   ├── 06_children_vs_charges.png
│   │   ├── 07_sex_vs_charges.png
│   │   ├── 08_correlation_heatmap.png
│   │   ├── 09_bmi_smoker_charges.png
│   │   ├── 10_age_group_charges.png
│   │   ├── 11_smoker_distribution.png
│   │   ├── 12_region_smoker_charges.png
│   │   ├── 01_actual_vs_predicted_linear.png
│   │   ├── 02_actual_vs_predicted_polynomial.png
│   │   ├── 03_residuals_linear.png
│   │   ├── 04_residuals_polynomial.png
│   │   ├── 05_model_rmse_comparison.png
│   │   ├── 06_model_r2_comparison.png
│   │   └── .gitkeep
│   ├── models/
│   │   ├── linear_regression.joblib
│   │   ├── polynomial_regression.joblib
│   │   └── final_model.joblib
│   ├── business_insights.csv
│   ├── business_recommendations.csv
│   ├── final_model_name.txt
│   ├── model_comparison.csv
│   ├── preprocessor.joblib
│   ├── residual_summary.csv
│   └── top_10_prediction_errors.csv
├── .gitignore
├── README.md
└── requirements.txt
```

## Conclusion

The EDA identified meaningful associations between smoking status, age, BMI, region, and observed medical insurance charges. Linear Regression achieved the best test RMSE (**$4,551.72**) and test R² (**0.887252**) among the two evaluated models, while Polynomial Regression had slightly lower test MAE. Larger errors among high-charge cases remain an important limitation. Further data, subgroup evaluation, and monitoring would be needed before operational use.
