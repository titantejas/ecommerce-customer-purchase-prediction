import json
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from src import (
    ROOT, load_data, train_and_evaluate, predict_one,
    get_feature_columns, TARGET
)

st.set_page_config(
    page_title="ShopSmart | Purchase Prediction",
    page_icon="🛒",
    layout="wide"
)

st.markdown("""
<style>
.main {background-color: #f7f9fc;}
.block-container {padding-top: 1.5rem;}
.hero {
  padding: 1.35rem 1.6rem; border-radius: 16px;
  background: linear-gradient(115deg,#102a56,#2457a6);
  color: white; margin-bottom: 1rem;
}
.hero h1 {color:white; margin:0;}
.hero p {color:#e5edff; margin:.35rem 0 0 0;}
/* High-contrast metric cards: dark text on a white surface */
div[data-testid="stMetric"] {
  background: #ffffff !important;
  border: 1px solid #d9e2ef !important;
  padding: 14px !important;
  border-radius: 12px !important;
  box-shadow: 0 2px 8px rgba(15, 35, 65, 0.06);
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label *,
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] *,
div[data-testid="stMetric"] [data-testid="stMetricDelta"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {
  color: #172b4d !important;
  opacity: 1 !important;
  -webkit-text-fill-color: #172b4d !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  font-weight: 750 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
  font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return train_and_evaluate()

try:
    model, metrics = get_model()
    data = load_data()
except Exception as exc:
    st.error(f"Project setup error: {exc}")
    st.info("Check that the CSV exists in the data folder and install requirements.txt.")
    st.stop()

st.markdown("""
<div class="hero">
  <h1>🛒 ShopSmart — Customer Purchase Prediction</h1>
  <p>Machine Learning classification using Logistic Regression</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("ShopSmart")
    st.caption("E-Commerce Analytics")
    page = st.radio(
        "Navigate",
        ["Project Overview", "Exploratory Data Analysis", "Model Performance",
         "Predict Customer", "Dataset Explorer"]
    )
    st.divider()
    st.caption("Model: Logistic Regression")
    st.caption("Target: Purchase (0 / 1)")
    if st.button("Retrain model", use_container_width=True):
        with st.spinner("Training model..."):
            train_and_evaluate(force=True)
            get_model.clear()
        st.success("Model retrained successfully.")
        st.rerun()

if page == "Project Overview":
    st.subheader("Project Overview")
    st.write(
        "The system estimates whether a customer will complete a purchase "
        "during a website session using customer demographics, browsing "
        "behaviour and shopping activity."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{len(data):,}")
    c2.metric("Purchase Sessions", f"{metrics['purchase_count']:,}")
    c3.metric("No-Purchase Sessions", f"{metrics['no_purchase_count']:,}")
    c4.metric("Purchase Rate", f"{metrics['purchase_count']/len(data):.1%}")

    st.markdown("#### Model snapshot")
    cols = st.columns(5)
    for col, key, label in zip(
        cols, ["accuracy","precision","recall","f1_score","roc_auc"],
        ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]
    ):
        col.metric(label, f"{metrics[key]:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Purchase distribution")
        counts = data[TARGET].value_counts().reindex([0,1], fill_value=0)
        fig, ax = plt.subplots(figsize=(6,4))
        ax.bar(["No Purchase (0)", "Purchase (1)"], counts.values)
        ax.set_ylabel("Number of sessions")
        ax.set_title("Target Class Distribution")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("#### Project workflow")
        st.markdown("""
        1. Load and understand the customer dataset.
        2. Clean missing values and cap numerical outliers.
        3. Encode categorical data and scale numerical features.
        4. Train Logistic Regression on training data.
        5. Evaluate on a held-out test set.
        6. Predict purchase probability for new customers.
        """)
    st.info("The model is evaluated on a stratified 80:20 train-test split (random_state=42).")

elif page == "Exploratory Data Analysis":
    st.subheader("Exploratory Data Analysis")
    st.write("Explore the supplied dataset before model training.")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{data.shape[0]:,}")
    b.metric("Columns", f"{data.shape[1]}")
    c.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")

    st.markdown("#### Missing values by column")
    missing = data.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if len(missing):
        fig, ax = plt.subplots(figsize=(10,4))
        missing.plot(kind="bar", ax=ax)
        ax.set_ylabel("Missing values")
        ax.set_xlabel("")
        plt.xticks(rotation=35, ha="right")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.success("No missing values found.")

    st.markdown("#### Purchase rate by selected category")
    categorical = data.select_dtypes(include="object").columns.tolist()
    categorical = [x for x in categorical if x != "Customer_ID"]
    if categorical:
        chosen = st.selectbox("Choose category", categorical)
        summary = data.groupby(chosen, dropna=False)[TARGET].agg(["mean","count"]).reset_index()
        summary["mean"] = summary["mean"] * 100
        fig, ax = plt.subplots(figsize=(9,4))
        sns.barplot(data=summary, x=chosen, y="mean", ax=ax)
        ax.set_ylabel("Purchase rate (%)")
        ax.set_xlabel(chosen)
        ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(summary.rename(columns={"mean":"Purchase rate (%)","count":"Sessions"}), use_container_width=True)

    st.markdown("#### Numerical feature distributions")
    numeric = data.select_dtypes(include="number").columns.tolist()
    numeric = [x for x in numeric if x != TARGET]
    selected_num = st.selectbox("Choose numerical feature", numeric)
    fig, ax = plt.subplots(figsize=(9,4))
    sns.histplot(data[selected_num], kde=True, ax=ax)
    ax.set_title(f"Distribution of {selected_num}")
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Correlation heatmap")
    corr = data.select_dtypes(include="number").corr()
    fig, ax = plt.subplots(figsize=(11,7))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

elif page == "Model Performance":
    st.subheader("Model Performance — Logistic Regression")
    st.caption(f"Training records: {metrics['train_records']:,} | Test records: {metrics['test_records']:,}")
    metric_cols = st.columns(5)
    for col, key, label in zip(
        metric_cols, ["accuracy","precision","recall","f1_score","roc_auc"],
        ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]
    ):
        col.metric(label, f"{metrics[key]:.4f}")

    cm_path = ROOT / "reports" / "confusion_matrix.png"
    roc_path = ROOT / "reports" / "roc_curve.png"
    left, right = st.columns(2)
    with left:
        st.markdown("#### Confusion Matrix")
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
    with right:
        st.markdown("#### ROC Curve")
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)

    report_path = ROOT / "reports" / "classification_report.json"
    if report_path.exists():
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
        st.markdown("#### Classification report")
        st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

    st.warning(
        "Metrics shown are generated from the held-out test split. "
        "Actual performance should be interpreted in the context of the dataset."
    )

elif page == "Predict Customer":
    st.subheader("Predict Purchase for a New Customer")
    st.write("Enter customer and session details. The trained pipeline handles missing-value processing, encoding and scaling.")
    feature_cols = get_feature_columns(data)
    defaults = data[feature_cols].copy()
    values = {}
    with st.form("customer_prediction_form"):
        col1, col2, col3 = st.columns(3)
        containers = [col1, col2, col3]
        for idx, feature in enumerate(feature_cols):
            container = containers[idx % 3]
            series = defaults[feature]
            with container:
                if pd.api.types.is_numeric_dtype(series):
                    val = float(series.median())
                    if feature in ["Pages_Viewed","Products_Viewed","Cart_Items","Previous_Orders","Returns_Last_Year"]:
                        values[feature] = st.number_input(feature.replace("_"," "), min_value=0.0, value=max(0.0,val), step=1.0)
                    elif feature in ["Age"]:
                        values[feature] = st.number_input("Age", min_value=18.0, max_value=100.0, value=float(min(100,max(18,val))), step=1.0)
                    elif feature == "Email_Open_Rate":
                        values[feature] = st.slider("Email Open Rate", 0.0, 1.0, float(min(1,max(0,val))), 0.01)
                    elif feature == "Customer_Rating":
                        values[feature] = st.slider("Customer Rating", 1.0, 5.0, float(min(5,max(1,val))), 0.1)
                    elif feature == "Discount_Percent":
                        values[feature] = st.number_input("Discount Percent", min_value=0.0, max_value=100.0, value=float(min(100,max(0,val))))
                    else:
                        values[feature] = st.number_input(feature.replace("_"," "), value=val, step=0.5)
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist())
                    if not options:
                        options = ["Unknown"]
                    values[feature] = st.selectbox(feature.replace("_"," "), options)
        submitted = st.form_submit_button("Predict Purchase", type="primary", use_container_width=True)

    if submitted:
        prediction, probability = predict_one(model, values)
        st.divider()
        if prediction == 1:
            st.success("Prediction: Likely to Purchase (1)")
        else:
            st.warning("Prediction: Not Likely to Purchase (0)")
        st.metric("Estimated purchase probability", f"{probability:.1%}")
        st.progress(probability)
        st.caption("Probability is the model's estimated likelihood, not a guarantee of an actual purchase.")

        history_path = ROOT / "reports" / "prediction_history.csv"
        row = pd.DataFrame([values])
        row["Predicted_Purchase"] = prediction
        row["Purchase_Probability"] = probability
        if history_path.exists():
            old = pd.read_csv(history_path)
            row = pd.concat([old, row], ignore_index=True)
        row.to_csv(history_path, index=False)
        st.download_button(
            "Download this prediction",
            data=row.tail(1).to_csv(index=False).encode("utf-8"),
            file_name="customer_purchase_prediction.csv",
            mime="text/csv"
        )

elif page == "Dataset Explorer":
    st.subheader("Dataset Explorer")
    st.write("Preview the dataset supplied with the project.")
    search = st.text_input("Search within displayed records (optional)")
    view = data.copy()
    if search:
        mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
        view = view[mask]
    st.dataframe(view, use_container_width=True, height=480)
    st.download_button(
        "Download dataset CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="Ecommerce_Purchase_Prediction_DataSet.csv",
        mime="text/csv"
    )
    st.markdown("#### Data types")
    st.dataframe(pd.DataFrame({
        "Column": data.columns,
        "Data type": data.dtypes.astype(str).values,
        "Missing values": data.isna().sum().values
    }), use_container_width=True)
