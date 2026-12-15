# Nova Gen Labs — Binary Health Risk Classification

A machine learning classification project built to predict binary health outcomes (`Target`) using patient biometric, clinical, and lifestyle metrics from the **NovaGen** dataset.

## Dataset Overview
* **File:** `novagen_dataset.csv`
* **Size:** 9,549 records across 23 columns (22 features + 1 binary target)
* **Data Types:** 10 `float64`, 8 `int64`, and 5 `bool` columns with zero missing values.
* **Key Features:**
  * **Clinical & Biometric:** `Age`, `BMI`, `Blood_Pressure`, `Cholesterol`, `Glucose_Level`, `Heart_Rate`, `MedicalHistory`, `Allergies`, `Blood_Group` (`AB`, `B`, `O`)
  * **Lifestyle & Wellness:** `Sleep_Hours`, `Exercise_Hours`, `Water_Intake`, `Stress_Level`, `Smoking`, `Alcohol`, `Diet`, `Diet_Type` (`Vegan`, `Vegetarian`), `MentalHealth`, `PhysicalActivity`
  * **Target:** `Target` (Binary classes: `0` and `1`)

## Workflow & Methodology
1. **Exploratory Data Analysis (EDA):** Checked schema integrity, data types, and feature-to-target linear correlations via a heatmap (`BMI` showed the strongest linear correlation with `Target` at `0.42`, followed by `Stress_Level` at `0.11`).
2. **Train-Test Split:** Partitioned the dataset using an 80/20 split (`7,639` training samples, `1,910` test samples, `random_state=42`).
3. **Model Training & Comparison:** Evaluated multiple classification and ensemble architectures:
   * **XGBoost Classifier** (`n_estimators=100`, `max_depth=3`, `learning_rate=0.1`)
   * **Hard Voting Classifier** (combining `LogisticRegression`, `SVC`, and `DecisionTreeClassifier`)
   * **Stacking Classifier** (using `LogisticRegression`, `SVC`, and `DecisionTreeClassifier` as base estimators with a `LogisticRegression` meta-learner and 5-fold cross-validation)

## Model Performance (Test Set — 1,910 Samples)

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** | **91.94%** | **0.92** | **0.92** | **0.92** |
| **Stacking Classifier** | 83.77% | 0.84 | 0.84 | 0.84 |
| **Voting Classifier** | 82.88% | 0.83 | 0.83 | 0.83 |

> **Key Takeaway:** Gradient-boosted decision trees (**XGBoost**) significantly outperformed linear and margin-based ensembles (`~92%` vs. `~84%` accuracy), capturing non-linear interactions across clinical and lifestyle features without requiring manual feature scaling.

## Project Structure
```text
├── Nova_Gen_Labs_Project.ipynb   # Main Jupyter Notebook (EDA, training, evaluation)
├── novagen_dataset.csv           # Cleaned dataset (9,549 rows × 23 columns)
├── README.md                     # Project documentation
└── .gitignore                    # Git ignore rules