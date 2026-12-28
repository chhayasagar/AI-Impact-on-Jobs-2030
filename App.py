import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AI Job Impact Analyzer", page_icon="🤖", layout="wide")

TARGET = "Risk_Category"
# Risk_Category is derived from this column, so the model must not see it (data leakage)
LEAKY = "Automation_Probability_2030"
CATEGORICAL = ["Job_Title", "Education_Level"]


@st.cache_data
def load_data():
    return pd.read_csv("AI_Impact_on_Jobs_2030.csv")


@st.cache_resource
def train_model(df):
    X = pd.get_dummies(df.drop(columns=[TARGET, LEAKY]), columns=CATEGORICAL)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, list(X.columns), accuracy


df = load_data()
model, columns, accuracy = train_model(df)

st.title("🤖 AI Job Impact Analyzer - 2030")
st.caption("Job automation risk analysis and prediction")

job = st.sidebar.selectbox("Select Job Title", sorted(df["Job_Title"].unique()))
job_data = df[df["Job_Title"] == job]

col1, col2, col3 = st.columns(3)
col1.metric("Total Records", len(df))
col2.metric("Job Titles", df["Job_Title"].nunique())
col3.metric("Records for this Job", len(job_data))

st.header(f"📌 {job}: Average Profile")
col1, col2, col3 = st.columns(3)
col1.metric("Average Salary", f"${job_data['Average_Salary'].mean():,.0f}")
col2.metric("Years of Experience", f"{job_data['Years_Experience'].mean():.1f}")
col3.metric("Most Common Risk", job_data[TARGET].mode()[0])
col1, col2, col3 = st.columns(3)
col1.metric("AI Exposure Index", f"{job_data['AI_Exposure_Index'].mean():.2f}")
col2.metric("Automation Probability", f"{job_data[LEAKY].mean():.1%}")
col3.metric("Tech Growth Factor", f"{job_data['Tech_Growth_Factor'].mean():.2f}")

skills = [c for c in df.columns if c.startswith("Skill_")]
st.subheader("Average Skill Profile")
st.bar_chart(job_data[skills].mean())

st.header("🔮 Predict Automation Risk")
with st.form("predict"):
    col1, col2 = st.columns(2)
    education = col1.selectbox("Education Level", sorted(df["Education_Level"].unique()))
    values = {}
    numeric = ["Average_Salary", "Years_Experience", "AI_Exposure_Index", "Tech_Growth_Factor"]
    for i, name in enumerate(numeric + skills):
        box = col1 if i % 2 == 0 else col2
        values[name] = box.slider(
            name.replace("_", " "),
            float(df[name].min()),
            float(df[name].max()),
            float(job_data[name].mean()),
            key=f"{job}-{name}",
        )
    submitted = st.form_submit_button("Predict Risk")

if submitted:
    row = pd.DataFrame([{**values, "Job_Title": job, "Education_Level": education}])
    row = pd.get_dummies(row, columns=CATEGORICAL).reindex(columns=columns, fill_value=0)
    probabilities = model.predict_proba(row)[0]
    best = probabilities.argmax()
    st.success(f"Predicted Risk: **{model.classes_[best]}** ({probabilities[best]:.0%} model probability)")
st.caption(
    f"Random Forest test accuracy: {accuracy:.1%}. "
    "Job title strongly determines the risk category in this dataset."
)

st.header("📊 Automation Risk Distribution")
fig, ax = plt.subplots(figsize=(8, 4))
df[TARGET].value_counts().plot(kind="bar", ax=ax)
ax.set_ylabel("Number of Records")
plt.xticks(rotation=0)
st.pyplot(fig)
