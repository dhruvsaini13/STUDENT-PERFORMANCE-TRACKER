import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Tracker", page_icon="🎓")


@st.cache_resource
def load_artifacts():
    with open("student_model.pkl", "rb") as f:
        return pickle.load(f)


art = load_artifacts()
model, scaler = art["model"], art["scaler"]
encoders, cols = art["encoders"], art["feature_columns"]
metrics = art["metrics"]

st.title("🎓 Student Performance Tracker")
st.write(
    "Predict a student's **math score** from background factors and their "
    "reading and writing scores, using a linear regression model."
)

c1, c2, c3 = st.columns(3)
c1.metric("R² score", f"{metrics['R2']:.2f}")
c2.metric("MAE (points)", f"{metrics['MAE']:.1f}")
c3.metric("RMSE (points)", f"{metrics['RMSE']:.1f}")

st.subheader("Student details")
inputs = {}
grid = st.columns(2)
for i, col in enumerate(cols):
    label = col.replace("_", " ").title()
    with grid[i % 2]:
        if col in encoders:
            inputs[col] = st.selectbox(label, list(encoders[col].classes_), key=col)
        else:
            inputs[col] = st.slider(label, 0, 100, 70, key=col)

if st.button("Predict math score"):
    row = pd.DataFrame([inputs])
    for col in encoders:
        if col in row.columns:
            row[col] = encoders[col].transform(row[col])
    row = row[cols]

    pred = float(model.predict(scaler.transform(row))[0])
    pred = max(0.0, min(100.0, pred))        # scores live between 0 and 100

    st.success(f"Predicted math score: {pred:.1f} / 100")
    st.progress(int(round(pred)))

    low = max(0.0, pred - metrics["RMSE"])
    high = min(100.0, pred + metrics["RMSE"])
    st.caption(
        f"Typical error is about ±{metrics['RMSE']:.1f} points, "
        f"so the likely range is {low:.0f} to {high:.0f}."
    )

st.info(
    "Educational demo. Predictions come from a simple model trained on a small "
    "public dataset and should not be used to make decisions about real students."
)