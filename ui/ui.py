import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pywt
import streamlit as st

# ---------- Paths (edit if yours differ) ----------
MODEL_DIR = Path(r"C:\Users\Tarik\Desktop\data science\image clasification project\model")
MODEL_PATH = MODEL_DIR / "saved_model.pkl"
JSON_PATH = MODEL_DIR / "clas_dictinary.json"

# Haar cascades ship with OpenCV, so no hard-coded path is needed
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(JSON_PATH) as f:
        class_dict = json.load(f)
    id_to_name = {v: k for k, v in class_dict.items()}
    return model, id_to_name


# ---------- Same feature extraction as training ----------
def w2d(img, mode="haar", level=1):
    im = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    im = np.float32(im) / 255.0
    coeffs = list(pywt.wavedec2(im, mode, level=level))
    coeffs[0] = np.zeros_like(coeffs[0])
    out = pywt.waverec2(coeffs, mode)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def extract_features(face_bgr):
    raw = cv2.resize(face_bgr, (32, 32))
    har = cv2.resize(w2d(face_bgr, "db1", 5), (32, 32))
    combined = np.vstack((raw.reshape(32 * 32 * 3, 1), har.reshape(32 * 32, 1)))
    return combined.reshape(1, 4096).astype(float)


def detect_faces_with_two_eyes(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    results = []
    for (x, y, w, h) in face_cascade.detectMultiScale(gray, 1.1, 5):
        eyes = eye_cascade.detectMultiScale(gray[y:y + h, x:x + w], 1.1, 6)
        if len(eyes) >= 2:
            results.append((x, y, w, h))
    return results


# ---------- UI ----------
st.set_page_config(page_title="Celebrity Classifier", page_icon="🎭")
st.title("🎭 Celebrity Face Classifier")
st.write("Upload a photo with a clearly visible face (both eyes visible).")

try:
    model, id_to_name = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded:
    data = np.frombuffer(uploaded.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    faces = detect_faces_with_two_eyes(image)
    if not faces:
        st.warning("No face with two visible eyes was found. Try another photo.")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.stop()

    annotated = image.copy()
    for i, (x, y, w, h) in enumerate(faces, start=1):
        face = image[y:y + h, x:x + w]
        feats = extract_features(face)
        probs = model.predict_proba(feats)[0]
        classes = model.classes_
        best = int(classes[np.argmax(probs)])

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), caption=f"Face {i}")
        with col2:
            st.subheader(f"{id_to_name[best]}  ({probs.max() * 100:.1f}%)")
            df = pd.DataFrame(
                {"Probability (%)": probs * 100},
                index=[id_to_name[int(c)] for c in classes],
            )
            st.bar_chart(df)

    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected faces", use_container_width=True)
