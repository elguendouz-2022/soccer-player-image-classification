# ⚽ Soccer Player Image Classification

An end-to-end machine learning image classification pipeline and web application that identifies soccer players from photos. The project uses OpenCV Haar cascades for automated face and eye detection, combines raw pixel data with 2D Discrete Wavelet Transforms (`PyWavelets`) for feature extraction, and compares three supervised learning classifiers via 5-fold cross-validation (`GridSearchCV`).

---

## 📊 Model Performance & Comparison

All models were trained inside a `StandardScaler` pipeline using an 80/20 stratified train-test split and evaluated with 5-fold `GridSearchCV`. **Logistic Regression** achieved the highest cross-validation accuracy at **91.19%**.

| Model | Best CV Accuracy | Best Hyperparameters |
| :--- | :---: | :--- |
| **Logistic Regression** | **91.19%** (`0.9119`) | `{'logisticregression__C': 1}` |
| **Support Vector Machine (SVM)** | **90.32%** (`0.9032`) | `{'svc__C': 0.1, 'svc__kernel': 'linear'}` |
| **Random Forest** | **89.45%** (`0.8945`) | `{'randomforestclassifier__n_estimators': 50}` |

---

## ⚙️ Machine Learning Pipeline

1. **Automated Data Cleaning & Face Cropping (`OpenCV`):**
   * Scans raw player image directories collected from Google Images.
   * Uses `haarcascade_frontalface_default.xml` and `haarcascade_eye.xml` to detect faces and verifies that **at least two eyes** are clearly visible before cropping and saving the Region of Interest (ROI).
2. **Feature Engineering (`PyWavelets` + `NumPy`):**
   * Resizes each cropped face image to `32x32` RGB pixels (`3,072` features).
   * Applies a 2D Discrete Wavelet Transform (`db1` wavelet, level `5`) to extract edge and facial structure details, resized to `32x32` grayscale (`1,024` features).
   * Stacks both representations into a **4,096-dimensional feature vector** per image.
3. **Model Training & Tuning (`scikit-learn`):**
   * Standardizes features using `StandardScaler` and runs `GridSearchCV` (`cv=5`) across **Logistic Regression**, **SVM**, and **Random Forest**.

---

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Computer Vision & Signal Processing:** `OpenCV` (`opencv-python`), `PyWavelets` (`pywt`), `NumPy`
* **Machine Learning & Data:** `scikit-learn`, `Pandas`
* **Backend & Frontend:** `Flask` & HTML/CSS/JavaScript

---

## 📁 Project Structure

```text
├── dataset/                   # Training and testing images of soccer players
├── model/                     # Saved trained model & class dictionary
├── open cv/                   # OpenCV Haar cascades for face and eye detection
├── server/                    # Backend helper scripts for image classification
├── ui/                        # Flask web application (app.py) & frontend interface
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes large local files & virtual environments
└── README.md                  # Project documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/elguendouz-2022/soccer-player-image-classification-
   cd soccer-player-image-classification-
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Flask web application:**
   ```bash
   python ui/app.py
   ```

4. **Open in your browser:**
   Go to `http://127.0.0.1:5000` to upload a photo and classify a soccer player.
