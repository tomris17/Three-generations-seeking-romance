#  OKCupid Age & Generation Prediction with Deep Learning

A deep learning project combining tabular profile data and Natural Language Processing (NLP) text representations to predict user **exact age** (regression) and **generational cohort** (multi-class classification) using the OKCupid dataset.

---

##  Project Overview

Online dating profiles contain both structured attributes (lifestyle habits, status, physical attributes) and rich unstructured text (personal essays). This project explores how effectively demographic and linguistic patterns can infer user demographics by training two separate Deep Neural Networks (DNNs) built with TensorFlow/Keras.

### Target Variables
- **Regression Task:** Continuous user `age`.
- **Classification Task:** Generational groups (`generation`):
  - **Millennial:** 18 – 32
  - **Gen X-er:** 33 – 47
  - **Boomers:** 48 – 70

---

##  Pipeline & Architecture

1. **Data Preprocessing & Cleaning:**
   - Handled missing values, normalized text, and removed HTML artifacts from all profile essays (`essay0` - `essay9`).
   - Categorical grouping and One-Hot Encoding for attributes (`sex`, `smokes`, `drinks`, `drugs`, `status`, `body_type`, `pets`, `orientation`).
   - Standard scaling for continuous features.
2. **Text Feature Extraction:**
   - Extracted aggregate writing metrics (character count, word count).
   - Extracted top 500 n-gram text representations using **TF-IDF Vectorization** across concatenated essay responses.
3. **Deep Learning Models (TensorFlow/Keras):**
   - **Regression Model:** Multi-layer Perceptron (Dense: 128 -> 64 -> 32 -> 1) with ReLU activations and MSE loss.
   - **Classification Model:** Deep Classifier (Dense: 128 -> 64 -> 32 -> 3) with Softmax activation and Categorical Crossentropy loss.
   - **Regularization:** Integrated `Dropout` (0.2 - 0.3) and `EarlyStopping` (monitoring `val_loss` with weight restoration) to combat high-dimensionality overfitting.

---

##  Model Performance & Results

| Model Task | Metric | Value | Baseline Reference |
| :--- | :--- | :--- | :--- |
| **Age Regression** | **MAE (Mean Absolute Error)** | **5.39 years** | 6.90 years (Median baseline) |
| **Age Regression** | **R² Score** | **0.3539** | — |
| **Generation Classification** | **Test Accuracy** | **69.0%** | ~63.6% (Majority class baseline) |

---

##  Tech Stack & Libraries

- **Language:** Python 3.x
- **Deep Learning Framework:** TensorFlow / Keras
- **Machine Learning & Preprocessing:** Scikit-Learn, NumPy, Pandas
- **NLP:** TF-IDF Vectorization, Regular Expressions (`re`)
- **Data Visualization:** Matplotlib, Seaborn

---

##  Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/okcupid-age-prediction.git
cd okcupid-age-prediction
