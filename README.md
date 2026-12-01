# Credit Card Fraud Detection

Finding fraud in 284,807 card transactions, of which 0.17% are fraud. Calling everything legitimate scores 99.83% accuracy and catches nothing, so models are compared on F1 and recall instead.

## Results

Test set: 56,962 transactions, 98 of them fraud.

| Model | F1 | AUC-ROC |
|---|---|---|
| **XGBoost (class weights)** | **0.86** | **0.97** |
| Random forest (SMOTE) | 0.84 | 0.97 |
| Random forest (class weights) | 0.84 | 0.95 |
| XGBoost (SMOTE) | 0.80 | 0.98 |
| Logistic regression (class weights) | 0.11 | 0.97 |
| Logistic regression (SMOTE) | 0.11 | 0.97 |

The chosen model caught 82 of 98 frauds (84% recall, 88% precision). SHAP shows V14 matters most, then V17 and V12.

## Run it

```bash
git clone https://github.com/hxxisq/credit_card_fraud_detection.git
cd credit_card_fraud_detection
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap kagglehub jupyter
jupyter notebook "Fraud Detection.ipynb"
```

The notebook downloads the [dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle.
