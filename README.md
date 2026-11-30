# Customer Churn Prediction: End-to-End ML Project

Devixo Solutions AI/ML Internship, Task 03

An end-to-end machine learning project that predicts whether a telecom customer will churn. It covers data preparation, feature engineering, model training, tuning, cross validation, model saving, and a Streamlit prediction app.

**Tech stack:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Pickle, Streamlit

## 1. Dataset

- **Source:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 rows and 21 columns
- **Target:** `Churn` (Yes = 1, No = 0)
- **Class balance:** 5,174 stayed and 1,869 churned (about 26.5% churn), so the data is imbalanced.
- **Features:** demographics, services subscribed, contract type, billing and payment details, tenure, monthly and total charges.

## 2. Workflow

1. **Data loading:** loaded the CSV with Pandas.
2. **Cleaning:** `TotalCharges` had 11 blank values (customers with tenure 0), converted to numeric and filled with 0. No duplicate rows were found (drop_duplicates applied as a safety step) and dropped `customerID`.
3. **Feature engineering:** created `AvgMonthlySpend`, `TenureGroup`, `NumServices` and `HasFamily`.
4. **Encoding:** one-hot encoding on categorical columns.
5. **Train/test split:** 80/20 with stratification (5,634 train, 1,409 test).
6. **Feature selection:** `SelectKBest` (ANOVA F-test) to keep the top 25 features.
7. **Scaling:** `StandardScaler`. The selector and scaler were fit on training data only to avoid data leakage.
8. **Model training:** Random Forest, SVM, Gradient Boosting and Decision Tree.
9. **Optimization:** `RandomizedSearchCV` (10 iterations, 5-fold CV, F1 scoring) on Random Forest and Gradient Boosting, then 5-fold cross validation on all models.
10. **Feature importance:** from the tuned Random Forest.
11. **Saving:** best model saved with Joblib and Pickle.
12. **Deployment (bonus):** Streamlit app for live predictions.

## 3. Model Selection

Four base models were trained, then Random Forest and Gradient Boosting were tuned. Because the data is imbalanced, **F1 score** was used as the main metric instead of accuracy.

Best parameters found:
- **Random Forest:** n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=4
- **Gradient Boosting:** n_estimators=200, learning_rate=0.1, max_depth=3, subsample=0.8

The **Tuned Random Forest** was selected as the final model because it had the highest test F1 score among all trained and tuned models.

## 4. Results

**Baseline models (test set):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Gradient Boosting | 0.8020 | 0.6610 | 0.5214 | 0.5830 | 0.8417 |
| SVM | 0.7878 | 0.6354 | 0.4706 | 0.5407 | 0.7902 |
| Random Forest | 0.7807 | 0.6132 | 0.4706 | 0.5325 | 0.8150 |
| Decision Tree | 0.7374 | 0.5050 | 0.5374 | 0.5207 | 0.6734 |

**Final model (Tuned Random Forest, test set):**

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.8070 | 0.6735 | 0.5294 | 0.5928 | 0.8440 |

**5-fold cross validation (F1):**

| Model | Mean F1 | Std |
|---|---|---|
| Gradient Boosting | 0.5772 | 0.0196 |
| Tuned Gradient Boosting | 0.5660 | 0.0165 |
| Tuned Random Forest | 0.5638 | 0.0258 |
| SVM | 0.5577 | 0.0252 |
| Random Forest | 0.5450 | 0.0239 |
| Decision Tree | 0.4873 | 0.0305 |

**Top features:** tenure (0.192), TotalCharges (0.160), MonthlyCharges (0.125), InternetService_Fiber optic (0.097), PaymentMethod_Electronic check (0.069).

Feature importance shows which features the model relies on most, but not the direction of the effect. Tenure and billing charges are the most influential features, followed by internet service type and payment method.

## 5. Limitations

- The model catches only about 53% of the customers who actually churn (recall 0.53), so many churners are missed.
- The dataset is imbalanced and no resampling technique (such as SMOTE) or class weighting was used.
- The final model was chosen by test F1. The top models have very close cross-validation scores (0.56 to 0.58, within one standard deviation), so the difference between them is small.
- Only 10 random search iterations were used for tuning, so a better parameter set may exist.
- The data comes from a single telecom company and a fixed time period, so it may not generalize to other markets.

## 6. Future Improvements

- Handle class imbalance with SMOTE or class weights, and tune the decision threshold to improve recall.
- Try XGBoost or LightGBM and a larger search (GridSearchCV or Optuna).
- Wrap preprocessing and model into a single Scikit-learn `Pipeline` for easier deployment.
- Add SHAP explanations to the Streamlit app.
- Deploy the app online (Streamlit Community Cloud) and monitor model performance over time.

## Project Files

- `Task_03_ML_Project.ipynb`: full notebook
- `churn_app/app.py`: Streamlit app
- `best_model.joblib` and `best_model.pkl`: saved model
- `scaler.joblib`, `all_columns.joblib`, `selected_cols.joblib`: preprocessing objects

## Run the App

```
pip install streamlit scikit-learn pandas joblib
python -m streamlit run app.py
```
