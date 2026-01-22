import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --- Load Model and Scaler ---
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load('best_model.pkl')  # Update path as needed
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_model_and_scaler()

# --- Input Form ---
st.title("🏠 Indian House Price Prediction App")
st.markdown("Enter the house features below to get an instant price prediction (in ₹) using the trained machine learning model.")

with st.form("input_form"):
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    grade = st.number_input("Grade", min_value=1, max_value=13, value=7)
    has_basement = st.selectbox("Has Basement", [0, 1], format_func=lambda x: "Yes" if x else "No")
    living_in_m2 = st.number_input("Living Area (m²)", min_value=20.0, max_value=800.0, value=120.0)
    renovated = st.selectbox("Renovated", [0, 1], format_func=lambda x: "Yes" if x else "No")
    nice_view = st.selectbox("Nice View", [0, 1], format_func=lambda x: "Yes" if x else "No")
    perfect_condition = st.selectbox("Perfect Condition", [0, 1], format_func=lambda x: "Yes" if x else "No")
    real_bathrooms = st.number_input("Bathrooms", min_value=1, max_value=6, value=2)
    has_lavatory = st.selectbox("Has Lavatory", [0, 1], format_func=lambda x: "Yes" if x else "No")
    single_floor = st.selectbox("Single Floor", [0, 1], format_func=lambda x: "Yes" if x else "No")
    month = st.number_input("Month of Sale", min_value=1, max_value=12, value=6)  # ✅ Added month input
    quartile_zone = st.number_input("Quartile Zone", min_value=1, max_value=4, value=2)
    submit = st.form_submit_button("Predict Price")

# --- Prediction ---
if submit:
    input_df = pd.DataFrame([{  
        'bedrooms': bedrooms,
        'grade': grade,
        'has_basement': has_basement,
        'living_in_m2': living_in_m2,
        'renovated': renovated,
        'nice_view': nice_view,
        'perfect_condition': perfect_condition,
        'real_bathrooms': real_bathrooms,
        'has_lavatory': has_lavatory,
        'single_floor': single_floor,
        'month': month,  # ✅ Include month
        'quartile_zone': quartile_zone
    }])
    num_cols = ['living_in_m2', 'real_bathrooms', 'bedrooms', 'grade', 'month', 'quartile_zone']
    input_df[num_cols] = scaler.transform(input_df[num_cols])
    price_pred = model.predict(input_df)[0]
    st.success(f"🏡 **Predicted House Price:** ₹{price_pred:,.2f}")

# --- Model Performance & Visualizations ---
st.header("Model Performance & Insights")

uploaded_test = st.file_uploader("Upload your test set CSV (df_test.csv) for evaluation and plots", type=['csv'])

if uploaded_test is not None:
    test = pd.read_csv(uploaded_test)

    # Convert boolean columns
    bool_cols = ['has_basement', 'renovated', 'nice_view', 'perfect_condition',
                 'has_lavatory', 'single_floor']
    for col in bool_cols:
        if col in test.columns:
            test[col] = test[col].astype(int)

    # Define expected features (now includes 'month')
    expected_features = [
        'bedrooms', 'grade', 'has_basement', 'living_in_m2',
        'renovated', 'nice_view', 'perfect_condition',
        'real_bathrooms', 'has_lavatory', 'single_floor',
        'month', 'quartile_zone'
    ]

    # Ensure all expected columns exist
    for col in expected_features:
        if col not in test.columns:
            test[col] = 0

    # Scale numeric columns
    num_cols = ['living_in_m2', 'real_bathrooms', 'bedrooms', 'grade', 'month', 'quartile_zone']
    test[num_cols] = scaler.transform(test[num_cols])

    # Prediction
    X_test = test[expected_features]
    y_test = test['price']
    y_pred = model.predict(X_test)

    # Metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    st.write(f"**Root Mean Squared Error (RMSE):** ₹{rmse:,.2f}")
    st.write(f"**Mean Absolute Error (MAE):** ₹{mae:,.2f}")
    st.write(f"**R² Score:** {r2:.4f}")

    # Actual vs Predicted Plot
    st.subheader("Actual vs Predicted Prices")
    fig1, ax1 = plt.subplots()
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.5, color='royalblue', ax=ax1)
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_xlabel("Actual Price (₹)")
    ax1.set_ylabel("Predicted Price (₹)")
    st.pyplot(fig1)

    # Residuals Plot
    st.subheader("Residuals Distribution")
    residuals = y_test - y_pred
    fig2, ax2 = plt.subplots()
    sns.histplot(residuals, bins=50, color='orange', kde=True, ax=ax2)
    ax2.set_xlabel("Residual (₹)")
    ax2.set_ylabel("Frequency")
    st.pyplot(fig2)

    # Feature Importances
    st.subheader("Top Feature Importances")
    importances = model.feature_importances_
    feat_names = X_test.columns
    feat_imp = pd.Series(importances, index=feat_names).sort_values(ascending=False)
    fig3, ax3 = plt.subplots()
    sns.barplot(
        x=feat_imp.values[:12],
        y=feat_imp.index[:12],
        hue=feat_imp.index[:12],
        palette="viridis",
        dodge=False,
        legend=False,
        ax=ax3
    )
    ax3.set_xlabel("Importance Score")
    ax3.set_ylabel("Feature")
    st.pyplot(fig3)


