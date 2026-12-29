import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from tensorflow.keras.models import load_model

BASE = Path(__file__).parent

st.set_page_config(page_title="Employee Attrition Predictor",
                   page_icon="👥", layout="wide")

# ---------- Style ----------
st.markdown("""
<style>
.hero {background: linear-gradient(90deg, #14213D, #3070AA);
       padding: 28px 32px; border-radius: 16px; color: white; margin-bottom: 20px;}
.hero h1 {color: white; margin: 0; font-size: 2.2rem;}
.hero p {margin: 6px 0 0 0; font-size: 1.05rem; opacity: 0.9;}
.result {padding: 24px; border-radius: 16px; text-align: center; margin-top: 10px;}
.result h2 {margin: 0; font-size: 2rem;}
.result p {margin: 6px 0 0 0; font-size: 1.1rem;}
.leave {background: #FDECEA; color: #B3261E; border: 2px solid #F5B7B1;}
.stay  {background: #E8F6EE; color: #1E7B45; border: 2px solid #A9DFBF;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>👥 Employee Attrition Predictor</h1>
  <p>Enter the employee details and the ANN model will predict whether the person will <b>Stay</b> or <b>Leave</b>.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Load files ----------
@st.cache_resource
def load_files():
    model = load_model(str(BASE / "attrition_model.keras"))
    preprocessor = joblib.load(BASE / "preprocessor.joblib")
    return model, preprocessor

@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "Employee Attrition.csv")
    return df.drop(columns=["Employee ID", "Attrition"])

model, preprocessor = load_files()
data = load_data()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About this app")
    st.write("A neural network (ANN) trained on **59,598 employees** using TensorFlow / Keras.")
    st.metric("Test accuracy", "about 74%")
    st.markdown("**How to use**")
    st.markdown("1. Fill in the details in each tab\n2. Click **Predict**\n3. Read the result and the risk bar")
    st.caption("This is a learning project. Use the result as a guide, not as a final decision.")

# ---------- Input groups ----------
groups = {
    "🧑 Personal": ["Age", "Gender", "Marital Status", "Number of Dependents",
                    "Education Level", "Distance from Home"],
    "💼 Job": ["Job Role", "Job Level", "Monthly Income", "Years at Company",
               "Number of Promotions", "Overtime", "Remote Work", "Performance Rating"],
    "😊 Work Experience": ["Work-Life Balance", "Job Satisfaction", "Employee Recognition",
                           "Leadership Opportunities", "Innovation Opportunities"],
    "🏢 Company": ["Company Size", "Company Tenure", "Company Reputation"],
}

# Any column not listed above goes into an "Other" tab, so nothing is missed
listed = [c for cols in groups.values() for c in cols]
other = [c for c in data.columns if c not in listed]
if other:
    groups["📋 Other"] = other

inputs = {}

def make_input(col, container):
    series = data[col]
    if pd.api.types.is_numeric_dtype(series):
        lo, hi, mid = int(series.min()), int(series.max()), int(series.median())
        if hi - lo > 1000:
            return container.number_input(col, min_value=lo, max_value=hi, value=mid)
        return container.slider(col, min_value=lo, max_value=hi, value=mid)
    options = sorted(series.unique())
    return container.selectbox(col, options)

tabs = st.tabs(list(groups.keys()))
for tab, cols in zip(tabs, groups.values()):
    with tab:
        left, right = st.columns(2)
        for i, col in enumerate(c for c in cols if c in data.columns):
            inputs[col] = make_input(col, left if i % 2 == 0 else right)

# ---------- Predict ----------
st.write("")
if st.button("🔮 Predict", type="primary", use_container_width=True):
    row = pd.DataFrame([inputs])[list(data.columns)]
    prob = float(model.predict(preprocessor.transform(row), verbose=0)[0][0])

    c1, c2 = st.columns([2, 1])
    with c1:
        if prob > 0.5:
            st.markdown(f"""<div class="result leave">
                <h2>⚠️ Likely to LEAVE</h2>
                <p>The model estimates a {prob:.1%} chance of leaving.</p></div>""",
                unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="result stay">
                <h2>✅ Likely to STAY</h2>
                <p>The model estimates only a {prob:.1%} chance of leaving.</p></div>""",
                unsafe_allow_html=True)
    with c2:
        st.metric("Probability of leaving", f"{prob:.1%}")
        st.metric("Probability of staying", f"{1 - prob:.1%}")

    st.write("**Attrition risk**")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption("Closer to 0% means low risk. Closer to 100% means high risk.")