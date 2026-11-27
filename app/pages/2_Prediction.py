import os
import pickle
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd
import streamlit as st
from config import DATA_PATH, FEATURES, MODEL_PATH

st.set_page_config(page_title="Prediction - Water Quality", page_icon="🔬", layout="wide")

st.title("🔬 Water Potability Prediction")
st.write("Enter physicochemical water parameters to check whether the water is safe for drinking.")
st.write("---")

WHO_STANDARDS = {
    "ph": ("pH (Acidity/Alkalinity)", 0.0, 14.0, 7.08, "6.5 – 8.5", lambda v: 6.5 <= v <= 8.5),
    "Hardness": ("Hardness (mg/L)", 0.0, 500.0, 196.37, "< 300 mg/L", lambda v: v < 300),
    "Solids": ("Total Dissolved Solids (ppm)", 0.0, 65000.0, 22014.09, "< 500 ppm", lambda v: v < 500),
    "Chloramines": ("Chloramines (ppm)", 0.0, 15.0, 7.12, "< 4 ppm", lambda v: v < 4),
    "Sulfate": ("Sulfate (mg/L)", 0.0, 600.0, 333.78, "< 250 mg/L", lambda v: v < 250),
    "Conductivity": ("Conductivity (μS/cm)", 0.0, 900.0, 426.21, "< 400 μS/cm", lambda v: v < 400),
    "Organic_carbon": ("Organic Carbon (ppm)", 0.0, 35.0, 14.28, "< 2 ppm", lambda v: v < 2),
    "Trihalomethanes": ("Trihalomethanes (μg/L)", 0.0, 150.0, 66.40, "< 80 μg/L", lambda v: v < 80),
    "Turbidity": ("Turbidity (NTU)", 0.0, 10.0, 3.97, "< 1 NTU", lambda v: v < 1),
}

WHO_SAFE_PRESET = {
    "ph": 7.2,
    "Hardness": 150.0,
    "Solids": 400.0,
    "Chloramines": 2.5,
    "Sulfate": 200.0,
    "Conductivity": 350.0,
    "Organic_carbon": 1.5,
    "Trihalomethanes": 50.0,
    "Turbidity": 0.8,
}


@st.cache_resource
def load_artifacts():
    scaler_path = os.path.join(os.path.dirname(MODEL_PATH), "scaler.pkl")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


@st.cache_data
def get_feature_bounds():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        return df[FEATURES].describe()
    return None


if not os.path.exists(MODEL_PATH):
    st.error(f"Trained model not found at `{MODEL_PATH}`. Run `python model/train_model.py` first.")
    st.stop()

model, scaler = load_artifacts()

for feat, info in WHO_STANDARDS.items():
    st.session_state.setdefault(f"input_{feat}", float(info[3]))

preset_col1, preset_col2, _ = st.columns([1, 1, 3])
if preset_col1.button("Load Dataset Averages"):
    for feat, info in WHO_STANDARDS.items():
        st.session_state[f"input_{feat}"] = float(info[3])
if preset_col2.button("Load WHO Safe Example"):
    for feat, val in WHO_SAFE_PRESET.items():
        st.session_state[f"input_{feat}"] = float(val)

with st.form("prediction_form"):
    st.subheader("Water Quality Parameters")
    cols = st.columns(3)
    user_inputs = {}
    for idx, feat in enumerate(FEATURES):
        label, min_v, max_v, _, who_range, _ = WHO_STANDARDS[feat]
        with cols[idx % 3]:
            user_inputs[feat] = st.number_input(
                f"{label} (WHO: {who_range})",
                min_value=float(min_v),
                max_value=float(max_v),
                step=0.1,
                key=f"input_{feat}",
            )

    submitted = st.form_submit_button("Predict Water Potability", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([user_inputs], columns=FEATURES)
    input_df["ph_hardness"] = input_df["ph"] * input_df["Hardness"]
    input_df["solids_conductivity"] = input_df["Solids"] / (input_df["Conductivity"] + 1)
    input_df["chloramines_trihalomethanes"] = input_df["Chloramines"] * input_df["Trihalomethanes"]

    scaled_features = scaler.transform(input_df)
    prediction = int(model.predict(scaled_features)[0])
    probabilities = model.predict_proba(scaled_features)[0]
    safe_prob = float(probabilities[1]) * 100
    unsafe_prob = float(probabilities[0]) * 100

    st.write("---")
    st.subheader("Prediction Result")
    res_col1, res_col2 = st.columns([2, 1])

    with res_col1:
        if prediction == 1:
            st.success(f"### ✅ Potable (Safe to Drink)\nConfidence: **{safe_prob:.1f}%**")
        else:
            st.error(f"### ⚠️ Not Potable (Unsafe to Drink)\nConfidence: **{unsafe_prob:.1f}%**")

    with res_col2:
        st.metric("Potable Probability", f"{safe_prob:.1f}%")
        st.metric("Not Potable Probability", f"{unsafe_prob:.1f}%")

    st.subheader("WHO Guideline Comparison")
    checks = []
    for feat in FEATURES:
        label, _, _, _, who_range, check_fn = WHO_STANDARDS[feat]
        val = user_inputs[feat]
        checks.append({
            "Parameter": label,
            "Input Value": round(val, 2),
            "WHO Safe Range": who_range,
            "Within WHO Guideline": "Yes" if check_fn(val) else "No",
        })
    st.dataframe(pd.DataFrame(checks), use_container_width=True, hide_index=True)
