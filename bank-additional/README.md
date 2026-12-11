# Bank Marketing: Term Deposit Prediction

Predict whether a bank client will subscribe to a term deposit after a
telemarketing call. The goal is not the highest score, but running a full
classification process in the right order.

## Goal
A bank calls clients to sell term deposits. Each call costs time and money,
and most calls fail. Predict who is likely to subscribe, so the bank can
call the right people.

## Dataset
41188 rows, 20 input features, 1 target. Imbalanced: about 11% say yes.
Source: UCI Machine Learning Repository (Bank Marketing, bank-additional-full).

| Column | Description |
|--------|-------------|
| age | Age of the client |
| job | Type of job |
| marital | Marital status |
| education | Education level |
| default | Has credit in default |
| housing | Has a housing loan |
| loan | Has a personal loan |
| contact | Contact type (cellular / telephone) |
| month | Last contact month |
| day_of_week | Last contact day |
| duration | Call duration (dropped, data leakage) |
| campaign | Number of contacts in this campaign |
| pdays | Days since last contact (999 = never) |
| previous | Number of previous contacts |
| poutcome | Outcome of previous campaign |
| emp.var.rate | Employment variation rate |
| cons.price.idx | Consumer price index |
| cons.conf.idx | Consumer confidence index |
| euribor3m | 3 month euribor rate |
| nr.employed | Number of employees |
| y | Subscribed a term deposit (target) |

## Steps
1. **EDA** - Explore the data, confirm the class imbalance (11% yes).
2. **Target analysis** - Check which groups subscribe more than the 11% base.
3. **Preprocessing** - Handle outliers, keep "unknown" as a category, encode.
4. **Base model** - Compare models with cross validation.
5. **Shuffle fix** - Data is time ordered; shuffle the folds or results break.
6. **Model comparison** - LR, CART, RF, LGBM by ROC-AUC.
7. **Tuning** - GridSearchCV on the best models (LGBM, RF).
8. **Result** - LGBM best (ROC-AUC 0.81). Recall stays low because of imbalance.

## Notes
- Accuracy is misleading on imbalanced data (89% by always saying no).
- ROC-AUC is used as the fair comparison metric.
- Recall can be raised with threshold tuning or class weights (left for the reader).

## Tech Stack
Python, pandas, numpy, scikit-learn, lightgbm, matplotlib, seaborn
