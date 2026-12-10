# Medical Insurance Cost Prediction

Predict individual medical insurance cost using a regression model.

## Goal
Predict the yearly medical cost (`charges`) of a person from simple
features like age, BMI, and smoking status.

## Dataset
1338 rows, 7 columns.

| Column | Description |
|--------|-------------|
| age | Age of the person |
| sex | Gender (male / female) |
| bmi | Body Mass Index (kg/m²) |
| children | Number of dependents |
| smoker | Smoker or not |
| region | Region in the US |
| charges | Medical cost (target) |

## Steps
1. **EDA** - Look at the data: distributions, categories, correlations.
2. **Preprocessing** - Check outliers and missing values, encode categorical columns.
3. **Base model** - Train a Linear Regression as a starting point (R² = 0.78).
4. **Feature engineering** - Add new features:
   - `obez` (BMI >= 30)
   - `smoker_bmi` (smoker × BMI)
   - `smoker_obez` (smoker × obese)
   - `yas_grup` (age groups)

   Score improved: R² 0.78 -> 0.88.
5. **Overfit check** - Compare train and test scores (close -> no overfit).
6. **Model comparison** - Compare 8 models with cross-validation.
7. **Hyperparameter tuning** - Tune the best tree models (GBM, CatBoost) with GridSearchCV.

## Results

| Model | CV R² |
|-------|-------|
| **Linear Regression** | **0.86** |
| GBM (tuned) | 0.86 |
| CatBoost (tuned) | 0.86 |

Final model: **Linear Regression**

- Test R²: 0.88
- CV R²: 0.86
- RMSE: 4282
- MAE: 2354

## Key Takeaway
Good feature engineering + a simple model can beat complex models.
After adding the right features, Linear Regression was better than
tuned Gradient Boosting and CatBoost.

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm catboost
python main.py
```
