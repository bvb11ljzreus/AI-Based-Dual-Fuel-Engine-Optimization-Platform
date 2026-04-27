from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Engine Digital Twin", layout="wide")
st.title("甲醇/柴油双燃料发动机数字孪生预测界面")

model_path = Path("../outputs/models/RandomForest.joblib")
if not model_path.exists():
    st.warning("未找到训练模型，请先执行 `python main.py --train`。")
    st.stop()

model = joblib.load(model_path)

feature_names = [
    "Compression Ratio",
    "Methanol Injection Quantity",
    "Methanol Injection Duration",
    "Diesel Injection Duration",
    "Injection Interval",
]

cols = st.columns(4)
inputs = []
for i, name in enumerate(feature_names):
    with cols[i % 4]:
        val = st.slider(name, 0.0, 1.0, 0.5, 0.01)
        inputs.append(val)

if st.button("实时预测"):
    x = np.array(inputs, dtype=float).reshape(1, -1)
    pred = model.predict(x).reshape(-1)
    st.subheader("预测输出")
    st.dataframe(pd.DataFrame({"OutputIndex": list(range(len(pred))), "PredValue": pred}))
