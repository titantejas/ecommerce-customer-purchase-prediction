# Project Brief Compliance Checklist

| Sapphire IQ requirement | Implementation |
|---|---|
| Understand e-commerce dataset | Dataset Explorer and EDA |
| Exploratory data analysis | EDA dashboard: distributions, category purchase rates, correlations |
| Data cleaning | Missing-value imputation in the ML pipeline |
| Missing value treatment | Median for numeric; most frequent for categorical |
| Outlier handling | IQR-based capping in numeric preprocessing |
| Categorical encoding | OneHotEncoder |
| Feature scaling | StandardScaler |
| Logistic Regression | Scikit-learn LogisticRegression |
| Binary output | 0 = No Purchase; 1 = Purchase |
| Accuracy | Model Performance page |
| Precision | Model Performance page |
| Recall | Model Performance page |
| F1-score | Model Performance page |
| Confusion Matrix | Generated test-set plot |
| ROC-AUC | Model Performance page and ROC curve |
| New customer prediction | Predict Customer page |

## Dataset-specific notes

- Dataset supplied: 10,000 records and 19 columns.
- Target column: `Purchase`.
- Class counts in the supplied data: 6,480 purchase sessions and 3,520 no-purchase sessions.
- `Customer_ID` is retained in the source CSV but excluded from model training.
