import pandas as pd
import plotly.express as px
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

overview, predict, compare, explore = st.tabs(["📌 Job Overview", "🔮 Predict Risk", "⚖️ Compare Jobs", "📊 Explore Data"])

col1, col2, col3 = st.columns(3)
col1.metric("Total Records", len(df))
col2.metric("Job Titles", df["Job_Title"].nunique())
col3.metric("Records for this Job", len(job_data))

with overview:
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
    avg = job_data[skills].mean()
    radar = px.line_polar(r=avg.values, theta=[c.replace("Skill_", "Skill ") for c in skills], line_close=True)
    radar.update_traces(fill="toself")
    st.plotly_chart(radar)

with predict:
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
        label = model.classes_[best]
        show = {"Low": st.success, "Medium": st.warning, "High": st.error}[label]
        show(f"Predicted Risk: **{label}** ({probabilities[best]:.0%} model probability)")
        for name, p in zip(model.classes_, probabilities):
            st.progress(float(p), text=f"{name}: {p:.0%}")
    st.caption(
        f"Random Forest test accuracy: {accuracy:.1%}. "
        "Job title strongly determines the risk category in this dataset."
    )

with compare:
    jobs = st.multiselect("Choose jobs to compare", sorted(df["Job_Title"].unique()), default=sorted(df["Job_Title"].unique())[:3])
    metric = st.selectbox("Compare by", ["Average_Salary", LEAKY, "AI_Exposure_Index", "Years_Experience", "Tech_Growth_Factor"], format_func=lambda x: x.replace("_", " "))
    if jobs:
        data = df[df["Job_Title"].isin(jobs)].groupby("Job_Title", as_index=False)[metric].mean()
        st.plotly_chart(px.bar(data.sort_values(metric), x=metric, y="Job_Title", orientation="h", color="Job_Title"))
    else:
        st.info("Select at least one job.")

with explore:
    risks = st.multiselect("Risk Category", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
    view = df[df[TARGET].isin(risks)]
    if view.empty:
        st.info("Select at least one risk category.")
    else:
        st.plotly_chart(px.pie(view, names=TARGET, hole=0.4, title="Risk Distribution"))
        st.plotly_chart(px.scatter(view, x="Years_Experience", y="Average_Salary", color=TARGET, hover_data=["Job_Title"], title="Salary vs Experience"))
        st.dataframe(view)
        st.download_button("⬇️ Download filtered data", view.to_csv(index=False), "filtered_jobs.csv", "text/csv")
