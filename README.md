# E-Commerce Customer Purchase Prediction

**Company case study:** ShopSmart  
**Domain:** E-Commerce  
**Learning type:** Supervised Learning  
**ML category:** Binary Classification  
**Algorithm:** Logistic Regression  
**Target:** `Purchase` (0 = No Purchase, 1 = Purchase)

This project implements the requirements in the supplied Sapphire IQ project brief using the supplied 10,000-row CSV dataset.

## Features

- Dataset inspection and exploratory data analysis
- Missing-value treatment:
  - Numerical columns: median imputation
  - Categorical columns: most-frequent imputation
- Outlier handling: IQR-based capping fitted only on training data
- Categorical encoding: One-Hot Encoding
- Numerical feature scaling: StandardScaler
- Logistic Regression classification
- Stratified 80:20 train/test split
- Accuracy, Precision, Recall, F1-score, Confusion Matrix and ROC-AUC
- Streamlit dashboard and new-customer prediction form
- Exportable dataset and prediction CSV files

`Customer_ID` is excluded from model inputs because it is a unique identifier, not a behavioural feature. `Purchase` is the dependent/target variable.

## 1. Requirements

- Windows 10/11, macOS or Linux
- Python 3.10 or 3.11 recommended
- Internet connection for the first installation of Python packages

## 2. Extract the ZIP

Extract `Ecommerce_Customer_Purchase_Prediction.zip` to a folder, for example:

`C:\Projects\Ecommerce_Customer_Purchase_Prediction`

Open that folder in VS Code.

## 3. Create and activate a virtual environment (Windows PowerShell)

Open the VS Code terminal and run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt instead:

```cmd
python -m venv venv
venv\Scripts\activate
```

## 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train the model

```bash
python train_model.py
```

The first training run creates:
- `artifacts/purchase_prediction_pipeline.joblib`
- `artifacts/metrics.json`
- `artifacts/feature_columns.json`
- `reports/confusion_matrix.png`
- `reports/roc_curve.png`
- `reports/classification_report.json`
- `reports/test_set_predictions.csv`

The training script uses a stratified 80:20 train/test split with `random_state=42`. Preprocessing is fitted within the training pipeline to avoid fitting transformations on the test data.

## 6. Run the web application

```bash
streamlit run app.py
```

The application opens in your browser, normally at:

`http://localhost:8501`

If the browser does not open automatically, copy that address into Chrome.

## 7. Dashboard pages

1. **Project Overview** — dataset size, purchase distribution, and model summary.
2. **Exploratory Data Analysis** — missing values, purchase rates, distributions, and correlation heatmap.
3. **Model Performance** — classification metrics, confusion matrix, ROC curve, and classification report.
4. **Predict Customer** — enter a new customer's information and obtain the predicted class and purchase probability.
5. **Dataset Explorer** — inspect and download the supplied CSV.

Use **Retrain model** in the sidebar after changing the dataset.

## 8. Stop the application

In the terminal press:

```text
Ctrl + C
```

To leave the virtual environment:

```bash
deactivate
```

## 9. Project folder structure

```text
Ecommerce_Customer_Purchase_Prediction/
│
├── app.py
├── src.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── Ecommerce_Purchase_Prediction_DataSet.csv
│
├── artifacts/
│   └── (model and metrics generated after training)
│
└── reports/
    └── (evaluation plots and reports generated after training)
```

## 10. Troubleshooting

**`python` is not recognized**  
Install Python from https://www.python.org/downloads/ and enable **Add Python to PATH** during installation. Restart VS Code.

**`streamlit` is not recognized**  
Activate the virtual environment and run `python -m pip install -r requirements.txt`. Then run `python -m streamlit run app.py`.

**Dataset not found**  
Confirm the CSV is located at `data/Ecommerce_Purchase_Prediction_DataSet.csv` relative to `app.py`.

**Port 8501 is already in use**  
Run `streamlit run app.py --server.port 8502`.

**Want to retrain**  
Run `python train_model.py`, or use the Retrain model button in the dashboard.

## Important notes

- Model metrics are calculated from the held-out test data and are not hard-coded.
- The prediction probability is an estimate, not a guarantee.
- This project is an educational machine-learning implementation. Validate performance on representative real-world data before using it for business decisions.


## Dashboard appearance

The dashboard uses high-contrast metric cards (white cards with dark navy labels and values) so the KPI text remains readable in Streamlit's dark theme. If an older app process is still open after replacing the files, stop it with `Ctrl + C` and restart `streamlit run app.py`.


## Project summary

A supervised machine learning classification project that predicts e-commerce customer purchase likelihood using Logistic Regression, with evaluation metrics and a Streamlit dashboard.
