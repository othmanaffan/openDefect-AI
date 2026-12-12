import streamlit as st
import cv2
import numpy as np
from detector import detect

st.title("OpenDefect AI — reference baseline")
st.caption("Use aligned images under identical lighting. This prototype is not a trained AI model.")
def load(file):
    image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

ref = st.file_uploader("Normal reference", type=["png", "jpg", "jpeg"], key="ref")
sample = st.file_uploader("Inspection image", type=["png", "jpg", "jpeg"], key="sample")
threshold = st.slider("Difference threshold", 1, 255, 25)
if ref and sample:
    try:
        mask, heat, score = detect(load(ref), load(sample), threshold)
        st.metric("Changed pixel area", f"{score:.2%}")
        st.image(mask, caption="Difference mask")
        st.image(heat, caption="Difference heatmap")
    except ValueError as exc:
        st.error(str(exc))
