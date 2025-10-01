import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# Page Config
st.set_page_config(page_title="Breast Cancer Detection", layout="wide")
st.title("🔬 Breast Cancer Detection App")

# Load Dataset
@st.cache_data
def load_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df["target"] = cancer.target  # 0 = malignant, 1 = benign
    return df, cancer

data, cancer = load_data()

# Sidebar Inputs
st.sidebar.header("Input Features")

def user_input_features():
    features = {}
    # Just use first 10 features for easy input
    for i, col in enumerate(cancer.feature_names[:10]):
        features[col] = st.sidebar.slider(
            col,
            float(data[col].min()),
            float(data[col].max()),
            float(data[col].mean())
        )
    return pd.DataFrame(features, index=[0])

input_df = user_input_features()

# Model Training
X = data.drop("target", axis=1)
y = data["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

pred = model.predict(input_df)
pred_prob = model.predict_proba(input_df)

# Prediction Output
st.subheader("Prediction")
diagnosis = "Malignant" if pred[0] == 0 else "Benign"
st.write(f"*The predicted diagnosis is: {diagnosis}*")
st.write(f"Probability → Malignant: {pred_prob[0][0]*100:.2f}%, Benign: {pred_prob[0][1]*100:.2f}%")

# Graphs
st.subheader("📊 Feature Visualization")

# Correlation Heatmap
st.write("### Feature Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10,6))
sns.heatmap(data.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# Radar Chart: Your Input vs Mean
st.write("### Radar Chart: Your Input vs Dataset Mean")
radar_df = pd.DataFrame({
    'Feature': cancer.feature_names[:10],
    'Your Input': [input_df.iloc[0][col] for col in cancer.feature_names[:10]],
    'Dataset Mean': [data[col].mean() for col in cancer.feature_names[:10]]
})
fig2 = px.line_polar(radar_df, r='Your Input', theta='Feature', line_close=True, name='Your Input', markers=True)
fig2.add_scatterpolar(r=radar_df['Dataset Mean'], theta=radar_df['Feature'], line_close=True, name='Dataset Mean', markers=True)
st.plotly_chart(fig2)

# Confusion Matrix
st.subheader("📌 Model Performance")
y_pred_test = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_test)
fig3, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=cancer.target_names, yticklabels=cancer.target_names, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig3)

st.write(f"✅ *Model Accuracy:* {accuracy_score(y_test, y_pred_test)*100:.2f}%")