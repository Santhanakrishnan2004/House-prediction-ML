import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error


# ----------------------------------------
# 🏡 Load Dataset
# ----------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("HousingData.csv", na_values=["NA", "?", ""])
    df = df.fillna(df.mean(numeric_only=True))
    return df


df = load_data()

st.title("🏡 House Price Prediction Dashboard")
st.markdown(
    """
This interactive app predicts **house prices** using multiple regression models,  
shows coefficients/intercept values, and visualizes model performance dynamically.
"""
)

# ----------------------------------------
# 📊 Data Exploration
# ----------------------------------------
if st.checkbox("🔍 Show Dataset Preview"):
    st.dataframe(df.head())

if st.checkbox("📈 Show Correlation Heatmap"):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ----------------------------------------
# 🧹 Data Preprocessing
# ----------------------------------------
X = df.drop(columns=["MEDV"])
y = df["MEDV"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------
# ⚙️ Model Selection
# ----------------------------------------
st.sidebar.header("⚙️ Model Configuration")

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Linear Regression", "Ridge Regression", "Lasso Regression", "Random Forest"],
)

if model_choice == "Ridge Regression":
    alpha = st.sidebar.slider("Ridge Alpha", 0.1, 10.0, 1.0)
    model = Ridge(alpha=alpha)
elif model_choice == "Lasso Regression":
    alpha = st.sidebar.slider("Lasso Alpha", 0.001, 1.0, 0.1)
    model = Lasso(alpha=alpha)
elif model_choice == "Random Forest":
    n_estimators = st.sidebar.slider("Number of Trees", 50, 300, 100)
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
else:
    model = LinearRegression()

# ----------------------------------------
# 🧠 Model Training
# ----------------------------------------
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

st.subheader("📊 Model Performance")
st.write(f"**Model:** {model_choice}")
st.write(f"**R² Score:** {r2:.3f}")
st.write(f"**RMSE:** {rmse:.3f}")

# Display coefficients/intercepts for all models
if model_choice in ["Linear Regression", "Ridge Regression", "Lasso Regression"]:
    coef_df = pd.DataFrame(
        {"Feature": X.columns, "Coefficient (a)": model.coef_}
    ).sort_values("Coefficient (a)", ascending=False)
    st.write(f"**Intercept (b):** {model.intercept_:.3f}")
    st.dataframe(coef_df)
elif model_choice == "Random Forest":
    feat_imp = pd.DataFrame(
        {"Feature": X.columns, "Importance (a)": model.feature_importances_}
    ).sort_values("Importance (a)", ascending=False)
    st.write("**Intercept (b):** Not applicable for tree-based models 🌳")
    st.dataframe(feat_imp)

# ----------------------------------------
# 🔍 Visualizations
# ----------------------------------------
st.subheader("📉 Actual vs Predicted Prices")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(y_test, y_pred, color="royalblue")
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
ax.set_xlabel("Actual Price")
ax.set_ylabel("Predicted Price")
ax.set_title(f"{model_choice}: Actual vs Predicted Prices")
st.pyplot(fig)

# ----------------------------------------
# 🧩 Best Fit Line for 'Rooms' Feature (for Linear-like Models)
# ----------------------------------------
if model_choice in ["Linear Regression", "Ridge Regression", "Lasso Regression"]:
    st.subheader("🧩 Interactive Best Fit Line (RM vs MEDV)")

    slope = st.slider("Adjust slope (a)", -10.0, 10.0, float(model.coef_[5]), 0.1)
    intercept = st.slider(
        "Adjust intercept (b)", -50.0, 50.0, float(model.intercept_), 0.5
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X_test["RM"], y_test, color="skyblue", label="Actual")
    line = slope * X_test["RM"] + intercept
    ax.plot(X_test["RM"], line, color="red", label="Adjusted Line")
    ax.set_xlabel("Average Rooms (RM)")
    ax.set_ylabel("House Price (MEDV)")
    ax.legend()
    st.pyplot(fig)

# ----------------------------------------
# 🌳 Feature Importance (for Random Forest)
# ----------------------------------------
if model_choice == "Random Forest":
    st.subheader("🌳 Feature Importance Visualization")
    importances = pd.DataFrame(
        {"Feature": X.columns, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=importances, x="Importance", y="Feature", ax=ax)
    ax.set_title("Feature Importance")
    st.pyplot(fig)

# ----------------------------------------
# 🏠 Try Your Own Prediction
# ----------------------------------------
st.subheader("🏠 Predict Your Own House Price")

cols = st.columns(3)
user_inputs = {}
for i, feature in enumerate(X.columns):
    user_inputs[feature] = cols[i % 3].number_input(
        f"{feature}",
        float(df[feature].min()),
        float(df[feature].max()),
        float(df[feature].mean()),
    )

user_df = pd.DataFrame([user_inputs])
user_scaled = scaler.transform(user_df)
user_pred = model.predict(user_scaled)[0]

st.success(f"🏡 **Predicted House Price:** ${user_pred:.2f} (in 1000s of dollars)")

# ----------------------------------------
# 📈 Compare All Models (with coefficients)
# ----------------------------------------
if st.checkbox("📊 Compare All Models"):
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    for name, m in models.items():
        m.fit(X_train_scaled, y_train)
        y_pred_m = m.predict(X_test_scaled)
        results[name] = {
            "R2": r2_score(y_test, y_pred_m),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred_m)),
            "Intercept (b)": getattr(m, "intercept_", np.nan),
            "Slope (a)": (
                np.mean(getattr(m, "coef_", [np.nan]))
                if hasattr(m, "coef_")
                else np.mean(getattr(m, "feature_importances_", [np.nan]))
            ),
        }

    results_df = (
        pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    )
    st.dataframe(results_df)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x="Model", y="R2", data=results_df, ax=ax)
    ax.set_title("Model Comparison (R² Score)")
    ax.set_ylim(0, 1)
    st.pyplot(fig)

st.markdown("---")
st.caption("👩‍💻 Built by Santhana Krishnan | ML engineer 🚀")
