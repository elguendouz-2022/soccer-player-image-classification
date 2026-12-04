import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pywt
from flask import Flask, jsonify, render_template_string, request

# ---------- Paths (edit if yours differ) ----------
MODEL_DIR = Path(r"C:\Users\Tarik\Desktop\data science\image clasification project\model")
model = joblib.load(MODEL_DIR / "saved_model.pkl")
with open(MODEL_DIR / "clas_dictinary.json") as f:
    class_dict = json.load(f)
id_to_name = {v: k for k, v in class_dict.items()}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

app = Flask(__name__)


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


def classify(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    results = []
    for (x, y, w, h) in face_cascade.detectMultiScale(gray, 1.1, 5):
        eyes = eye_cascade.detectMultiScale(gray[y:y + h, x:x + w], 1.1, 6)
        if len(eyes) >= 2:
            probs = model.predict_proba(extract_features(image_bgr[y:y + h, x:x + w]))[0]
            best = int(model.classes_[np.argmax(probs)])
            results.append({
                "name": id_to_name[best],
                "confidence": round(float(probs.max()) * 100, 1),
                "probabilities": {
                    id_to_name[int(c)]: round(float(p) * 100, 1)
                    for c, p in zip(model.classes_, probs)
                },
            })
    return results


PAGE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Celebrity Classifier</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 600px; margin: 40px auto; padding: 0 16px; }
    img { max-width: 100%; margin-top: 16px; border-radius: 8px; }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin-top: 12px; }
    .bar { background: #4f8cff; height: 14px; border-radius: 4px; }
    .row { display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 14px; }
    .row span:first-child { width: 160px; }
  </style>
</head>
<body>
  <h2>Celebrity Face Classifier</h2>
  <input type="file" id="file" accept="image/*">
  <img id="preview" style="display:none">
  <div id="result"></div>
  <script>
    const fileInput = document.getElementById("file");
    const preview = document.getElementById("preview");
    const result = document.getElementById("result");

    fileInput.addEventListener("change", async () => {
      const file = fileInput.files[0];
      if (!file) return;
      preview.src = URL.createObjectURL(file);
      preview.style.display = "block";
      result.textContent = "Classifying...";

      const form = new FormData();
      form.append("image", file);
      const res = await fetch("/classify", { method: "POST", body: form });
      const data = await res.json();

      if (data.error) { result.textContent = data.error; return; }
      result.innerHTML = "";
      data.results.forEach((r, i) => {
        const bars = Object.entries(r.probabilities).map(([n, p]) =>
          `<div class="row"><span>${n}</span>
           <div class="bar" style="width:${p}%"></div><span>${p}%</span></div>`).join("");
        result.innerHTML += `<div class="card"><b>Face ${i + 1}: ${r.name} (${r.confidence}%)</b>${bars}</div>`;
      });
    });
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/classify", methods=["POST"])
def classify_route():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."})
    data = np.frombuffer(request.files["image"].read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"error": "Could not read that image."})
    results = classify(image)
    if not results:
        return jsonify({"error": "No face with two visible eyes was found. Try another photo."})
    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(debug=True)