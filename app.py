import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import io
import os
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Pneumonia Detector", page_icon="🩺", layout="centered")

st.title("Pneumonia detector — Chest X‑ray (CNN)")
st.write("Upload a chest X‑ray image (PNG / JPG / JPEG). The app will resize it to 64×64 and run your saved Keras model to predict `pneumonia` or `normal`.")

MODEL_PATH = "pneumonia_detector.h5"

@st.cache_resource
def load_cnn_model(path: str):
    if not os.path.exists(path):
        return None
    model = load_model(path)
    return model

model = load_cnn_model(MODEL_PATH)

if model is None:
    st.warning(f"Model file not found at '{MODEL_PATH}'. Place your model file in the same folder as this script or update MODEL_PATH.")
    st.info("To run locally: `streamlit run streamlit_pneumonia_detector.py` and make sure `pneumonia_detector.h5` is next to this file.")

uploaded_file = st.file_uploader("Choose a chest X‑ray image", type=["png", "jpg", "jpeg"]) 

# Optional UI: allow user to tweak preprocessing assumptions
st.sidebar.header("Preprocessing settings")
target_size = st.sidebar.number_input("Target image size (square)", min_value=16, max_value=512, value=64, step=1)
use_rescale = st.sidebar.checkbox("Rescale pixel values by 1/255 (recommended)", value=True)

# Some users have class indices flipped; let them invert mapping if needed
st.sidebar.header("Prediction mapping")
map_one_to = st.sidebar.selectbox("Model output value that indicates 'pneumonia'", options=["1 (default)", "0 (flip)"])

def preprocess_image_pil(pil_img: Image.Image, size: int, rescale: bool=True) -> np.ndarray:
    # convert to RGB (in case it's grayscale) and resize
    img = pil_img.convert("RGB")
    img = ImageOps.fit(img, (size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(img).astype(np.float32)
    if rescale:
        arr = arr / 255.0
    # expand dims for batch
    arr = np.expand_dims(arr, axis=0)
    return arr

if uploaded_file and model is not None:
    # Read the image bytes and display
    img_bytes = uploaded_file.read()
    pil_img = Image.open(io.BytesIO(img_bytes))
    st.subheader("Preview")
    st.image(pil_img, use_column_width=True)

    # Run prediction button
    if st.button("Run prediction"):
        with st.spinner("Preprocessing image and predicting..."):
            try:
                x = preprocess_image_pil(pil_img, size=target_size, rescale=use_rescale)

                # model.predict may return probability or class logits; handle common shapes
                preds = model.predict(x)
                # normalize preds to a single probability for class '1' if possible
                if isinstance(preds, (list, tuple)):
                    preds = np.array(preds)

                preds = np.asarray(preds)

                # handle (1,1), (1,), (1,2) etc.
                if preds.ndim == 2 and preds.shape[1] == 1:
                    prob = float(preds[0,0])
                elif preds.ndim == 1 and preds.shape[0] == 1:
                    prob = float(preds[0])
                elif preds.ndim == 2 and preds.shape[1] == 2:
                    # assume softmax over [normal, pneumonia] or [pneumonia, normal]
                    # we'll treat index 1 as "pneumonia probability"
                    prob = float(preds[0,1])
                else:
                    # fallback: take the max class index and map
                    pred_idx = int(np.argmax(preds, axis=1)[0])
                    prob = float(preds[0,pred_idx]) if preds.shape[1] > pred_idx else 0.0

                # Interpret mapping choice from sidebar
                pneumonia_value_is_one = (map_one_to == "1 (default)")

                # If model outputs a probability for class '1', use threshold 0.5
                if pneumonia_value_is_one:
                    predicted_label = "pneumonia" if prob >= 0.5 else "normal"
                    confidence = prob if predicted_label == "pneumonia" else 1 - prob
                else:
                    # If user flipped mapping, interpret prob as probability of class '0' being pneumonia
                    predicted_label = "pneumonia" if prob < 0.5 else "normal"
                    confidence = (1 - prob) if predicted_label == "pneumonia" else prob

                st.success(f"Prediction: {predicted_label}")
                st.info(f"Confidence: {confidence*100:.2f}%")

                # Show raw model outputs for debugging
                st.subheader("Model outputs (raw)")
                st.write(preds.tolist())

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# Helpful notes and run instructions
st.markdown("---")
st.subheader("Notes & how to run")
st.markdown(
    """
- This app expects your Keras model file named `pneumonia_detector.h5` in the same folder as this script. Change `MODEL_PATH` inside the script if different.
- By default the app resizes images to 64×64 and rescales pixel values by 1/255. Change these in the sidebar if your model used a different preprocessing.
- If your model was trained with a different class mapping (for example `'NORMAL' -> 0` and `'PNEUMONIA' -> 1` vs the opposite), use the "Prediction mapping" option in the sidebar to flip interpretation.
- Run locally with: `pip install -r requirements.txt` and `streamlit run streamlit_pneumonia_detector.py`.

Suggested requirements (create `requirements.txt`):
```
streamlit
tensorflow
Pillow
numpy
```
"""
)
