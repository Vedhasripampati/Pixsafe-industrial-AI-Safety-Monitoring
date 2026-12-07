import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.title("PixSafe - Check a Photo")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()
conf = st.slider("Confidence", 0.1, 0.9, 0.5, 0.05)
file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])

if file:
    rgb = np.array(Image.open(file).convert("RGB"))
    result = model(rgb[:, :, ::-1], conf=conf, verbose=False)[0]
    st.image(result.plot()[:, :, ::-1], caption="Detections")

    found = {model.names[int(c)] for c in result.boxes.cls}
    if "NO-Hardhat" in found:
        st.error("ALERT: Worker without a helmet")
    if "NO-Safety Vest" in found:
        st.error("ALERT: Worker without a safety vest")
    if not found & {"NO-Hardhat", "NO-Safety Vest"}:
        st.success("No missing PPE detected")
    st.write("Detected:", ", ".join(sorted(found)) or "nothing")