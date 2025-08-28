import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from scipy.stats import ks_2samp

# ---------------------
# Helper function: PSI
# ---------------------
def calculate_psi(expected, actual, buckets=10):
    """Population Stability Index (PSI)"""
    def scale_range(series, buckets):
        return pd.qcut(series.rank(method="first"), buckets, labels=False)

    expected_percents = np.histogram(scale_range(pd.Series(expected), buckets), bins=buckets)[0] / len(expected)
    actual_percents = np.histogram(scale_range(pd.Series(actual), buckets), bins=buckets)[0] / len(actual)

    psi_values = (expected_percents - actual_percents) * np.log(expected_percents / actual_percents)
    return np.sum(psi_values)

# ---------------------
# Load Dataset
# ---------------------
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a baseline model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Baseline performance
baseline_preds = model.predict(X_test)
baseline_acc = accuracy_score(y_test, baseline_preds)

# ---------------------
# Streamlit Dashboard
# ---------------------
st.title("🌸 ML Model Monitoring Dashboard")

st.sidebar.header("⚙️ Simulation Settings")
sample_size = st.sidebar.slider("Sample size of new data", 10, 50, 30)

# ---------------------
# Simulate new incoming data
# ---------------------
sampled = X_test.copy()
sampled["target"] = y_test.values
sampled = sampled.sample(sample_size, replace=True, random_state=42)

new_data = sampled.drop("target", axis=1)
y_true_new = sampled["target"]

# Introduce drift artificially
new_data["sepal length (cm)"] += np.random.normal(0, 0.5, sample_size)

# Predictions on drifted data
new_preds = model.predict(new_data)
new_acc = accuracy_score(y_true_new, new_preds)

# ---------------------
# Drift Detection
# ---------------------
st.subheader("📊 Performance Metrics")
st.metric("Baseline Accuracy", f"{baseline_acc:.2f}")
st.metric("New Accuracy (after drift)", f"{new_acc:.2f}")

# Feature Drift - KS Test
st.subheader("🔎 Drift Detection (KS-Test)")
drift_results = {}
for col in X.columns:
    stat, p_val = ks_2samp(X_test[col], new_data[col])
    drift_results[col] = p_val

drift_df = pd.DataFrame(list(drift_results.items()), columns=["Feature", "p-value"])
st.dataframe(drift_df)

# Feature Drift - PSI
st.subheader("📉 Drift Detection (PSI)")
psi_results = {}
for col in X.columns:
    psi_results[col] = calculate_psi(X_test[col], new_data[col])

psi_df = pd.DataFrame(list(psi_results.items()), columns=["Feature", "PSI"])
st.dataframe(psi_df)

st.info("👉 PSI > 0.25 indicates significant drift. 0.1–0.25 = moderate drift. <0.1 = stable.")
