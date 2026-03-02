# NN-Predict: Project Overview

## Student Performance Prediction with Neural Networks

**Author:** Gideon Ogunbanjo (Original) | **Project Type:** Deep Learning Regression  

---

## 1. Executive Summary

NN-Predict is a deep learning project that predicts student academic performance (Performance Index) based on five input features. The system uses a feedforward neural network implemented with Keras/TensorFlow to perform regression. The model achieves an **R² of ~0.99**, indicating excellent predictive accuracy.

---

## 2. Project Structure

```
NN-Predict-main/
├── App/
│   └── app.py              # Streamlit web interface for predictions
├── Data/
│   └── Student_Performance.csv   # Dataset (10,000 samples)
├── Model/
│   ├── model.ipynb         # Original Jupyter notebook (training & exploration)
│   ├── model.keras         # Saved trained neural network
│   ├── scaler.joblib       # StandardScaler for feature normalization
│   ├── training_history.png    # Loss/MAE curves over epochs
│   └── actual_vs_predicted.png # Scatter plot: actual vs predicted
├── run_training.py         # Standalone training & evaluation script
├── requirements.txt        # Python dependencies
├── PROJECT_OVERVIEW.md      # This document
├── generate_statistics.py  # Statistical representation & evaluation
└── statistics_report.png   # Performance evaluation visualizations
```

---

## 3. Dataset Description

### 3.1 Source
- **File:** `Student_Performance.csv`
- **Rows:** 10,000
- **Columns:** 6 (5 features + 1 target)

### 3.2 Features

| Feature | Type | Description | Range/Values |
|---------|------|-------------|--------------|
| Hours Studied | Numeric | Hours spent studying | 1–10 |
| Previous Scores | Numeric | Prior academic scores | 0–100 |
| Extracurricular Activities | Categorical | Yes/No | Encoded: Yes=0, No=1 |
| Sleep Hours | Numeric | Hours of sleep per night | 1–10 |
| Sample Question Papers Practiced | Numeric | Number of practice papers | 0–10 |

### 3.3 Target Variable
- **Performance Index:** Continuous numeric (0–100), represents predicted/expected student performance.

---

## 4. Data Preprocessing

1. **Encoding:** Extracurricular Activities: `Yes → 0`, `No → 1`
2. **Train/Test Split:** 80% train (8,000 samples), 20% test (2,000 samples), `random_state=42`
3. **Feature Scaling:** StandardScaler (zero mean, unit variance) applied to all 5 features

---

## 5. Neural Network Architecture

### 5.1 Model Design
- **Type:** Sequential feedforward network
- **Input Layer:** 5 neurons (one per feature), ReLU activation
- **Hidden Layer 1:** 16 neurons, ReLU activation
- **Hidden Layer 2:** 8 neurons, ReLU activation
- **Output Layer:** 1 neuron, Linear activation

### 5.2 Why These Choices?

| Design Choice | Rationale |
|--------------|-----------|
| **Linear output** | Regression predicts continuous values, not class probabilities |
| **ReLU in hidden layers** | Non-linearity, efficiency, reduced vanishing gradient |
| **MSE loss** | Standard for regression; penalizes larger errors more |
| **Adam optimizer** | Adaptive learning rate, robust convergence |
| **5 input features** | Matches the number of predictors in the dataset |

### 5.3 Training Configuration
- **Epochs:** 100
- **Batch Size:** 32
- **Validation Split:** 20% of training data
- **Metrics:** MSE (loss), MAE

---

## 6. Model Performance

### 6.1 Evaluation Metrics (Test Set)

| Metric | Value | Interpretation |
|--------|-------|-----------------|
| **MSE** | ~4.09 | Mean squared error; low indicates good fit |
| **RMSE** | ~2.02 | Root MSE; average error ~2 units on 0–100 scale |
| **MAE** | ~1.61 | Mean absolute error; predictions off by ~1.6 on average |
| **R²** | ~0.989 | ~98.9% of variance explained; excellent fit |

### 6.2 Sample Prediction
- **Input:** Hours=9, PrevScores=99, Extracurr=No, Sleep=9, Papers=5
- **Predicted Performance Index:** ~98.2

---

## 7. How to Run the Project

### 7.1 Install Dependencies
```bash
pip install -r requirements.txt
```

### 7.2 Train the Model
```bash
python run_training.py
```
This trains the model, saves `model.keras` and `scaler.joblib`, and generates performance plots.

### 7.3 Launch the Web App
```bash
streamlit run App/app.py
```
Then open the URL shown in the terminal (typically http://localhost:8501).

### 7.4 Generate Statistical Report
```bash
python generate_statistics.py
```
Creates `statistics_report.png` with performance visualizations.

---

## 8. Dependencies

| Package | Purpose |
|---------|---------|
| numpy | Numerical operations |
| pandas | Data handling |
| scikit-learn | Preprocessing, metrics, train/test split |
| tensorflow/keras | Neural network model |
| matplotlib, seaborn | Visualization |
| streamlit | Web app interface |
| joblib | Save/load scaler |

---

## 9. Educational Insights (from Creator)

1. **Output activation:** Use `linear` for regression; use `sigmoid`/`softmax` for classification.
2. **Input shape:** Must match number of features (here: 5).
3. **Hidden layers:** ReLU is common for regression due to non-linearity and gradient behavior.

---

## 10. Future Improvements

- Hyperparameter tuning (epochs, layers, units, learning rate)
- Cross-validation for robustness
- Feature importance analysis
- Model comparison (e.g., vs. Linear Regression, Random Forest)
