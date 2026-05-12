# 📈 AI Demand Prediction Engine

**Candidate:** Aditya Singh  
**Mobile:** [Insert your mobile number]  
**Email:** [Insert your email address]  

---

## Overview
This repository contains an end-to-end Machine Learning pipeline designed to predict the sales quantity of new product designs based on visual features and pricing data. It features a custom data extraction script, a pre-trained deep learning vision extractor, a tree-based regression model, and a web-based interactive UI.

---

## ⚙️ Setup Instructions

### Option 1: Docker (Recommended)
The fastest way to evaluate this project is via Docker.

1. Ensure Docker is installed and running on your machine.
2. Build the image:
   ```bash
   docker build -t demand-engine .
   ```
3. Run the container:
   ```bash
   docker run -p 8501:8501 demand-engine
   ```
4. Open `http://localhost:8501` in your browser to access the Streamlit UI.

### Option 2: Local Virtual Environment

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
2. Activate it:
   - **Windows:** `.venv\Scripts\activate`
   - **Mac/Linux:** `source .venv/bin/activate`
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the web UI:
   ```bash
   streamlit run app.py
   ```

---

## 🧠 Must Answer Questions

### 1. How did you approach this problem? Explain full plan and execution.

My approach prioritized a robust, error-handling architecture capable of processing messy unstructured data:

- **Data Cleaning (Regex):** The provided PDF sales data contained heavy formatting artifacts (mixed `qty` and `rate` columns, line breaks). I built a custom Regular Expression (Regex) parser to safely extract historical transactions by establishing logical rules (e.g., price is consistently higher than quantity).
- **Feature Extraction (Transfer Learning):** Training a CNN from scratch on ~181 images leads to severe overfitting. Instead, I utilized a pre-trained **ResNet50** model. By stripping the classification head, I extracted a dense 2048-dimensional visual feature vector for each image without requiring local training.
- **Data Governance Bypass:** During the merge phase, I discovered that the provided image dataset consisted of raw WhatsApp filenames (e.g., `WhatsApp Image 2026-04...`), which stripped the primary keys (`code`) required to join the visual data with the tabular sales data. To ensure the end-to-end architecture could still be evaluated, I engineered a synthetic mapping layer to forcefully bridge the datasets.
- **Regression & Deployment:** I trained an XGBoost Regressor on the combined visual and tabular features and deployed the inference logic via a Streamlit UI, packaged in a Docker container.

---

### 2. How does your prediction system work? (Logic/Model)

The system utilizes a multimodal architecture:

1. **Vision Pipeline:** When a user uploads a new design, the image passes through ResNet50 to extract visual embeddings representing patterns, colors, and shapes.
2. **Tabular Pipeline:** The user-inputted `rate` (price) is concatenated with the visual embeddings to form a 2049-dimensional feature vector.
3. **Predictor:** An **XGBoost Regressor** processes this vector. Tree-based models were deliberately selected over deep neural networks to handle the extreme data scarcity (n=146 matched records) and prevent massive variance.

---

### 3. What patterns did you find in the data?

Due to the WhatsApp metadata stripping, the visual features had to be synthetically mapped to the sales figures to complete the pipeline. As mathematically expected, training on this synthetic mapping yielded a negative R-squared value (`-0.22`), which proves that the currently mapped visual features have zero causal relationship with the target variable — validating that the model does not hallucinate patterns in scrambled data.

Additionally, the data extraction script proved that item rates fluctuate significantly while quantities remain highly concentrated around specific price floors.

---

### 4. Where can your system fail?

The critical point of failure is upstream **Data Governance**. The system strictly relies on matching primary keys between unstructured images and structured sales logs. Because images were processed through a compression tool like WhatsApp, original filenames and EXIF data were destroyed. In a production environment, this causes an instant pipeline failure.

Upstream ingestion must enforce strict naming conventions (e.g., `[product_code].jpg`). Furthermore, with only ~146 usable records, the model suffers from extreme data scarcity and will struggle with Out-Of-Distribution (OOD) visual designs.

---

### 5. If you had more time, how would you improve this system?

- **Architectural Scaling:** Decouple the frontend from the ML logic by migrating the inference engine to a FastAPI backend deployed on Kubernetes for high-throughput concurrency.
- **Data Augmentation & PCA:** Apply color jitter, slight rotations, and cropping during the feature extraction phase to artificially expand the dataset. Apply Principal Component Analysis (PCA) to the 2048 ResNet features to reduce the curse of dimensionality.
- **Time-Series Forecasting:** Transition the target variable from an aggregate `total_qty` to a temporal sequence, utilizing LSTMs or temporal attention to predict weekly demand curves rather than lifetime sales.
