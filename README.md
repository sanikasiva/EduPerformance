# EduPerformance
Student Performance Prediction with Neural Networks (Regression)

EduPerformance is a deep learning project that predicts student academic performance (Performance Index) based on five input features such as hours studied, previous scores, extracurricular activities, sleep hours, and sample question papers practiced. The system uses a feedforward neural network implemented with Keras/TensorFlow to perform regression. The model achieves an **R² of ~0.99**, indicating excellent predictive accuracy.

## Features

- **Neural-network-based regression** to predict a continuous performance index.
- **Input features**: hours studied, previous scores, extracurricular activities, sleep hours, sample question papers practiced.
- **Interactive web UI** built with Streamlit for easy experimentation.
- **Evaluation and statistics** scripts and plots for performance analysis.
```
## Repository structure (high level)

EduPerformance/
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
├── README.md               # This document
├── generate_statistics.py  # Statistical representation & evaluation
└── statistics_report.png   # Performance evaluation visualizations



## Dataset

- **Path**: `Data/Student_Performance.csv`
- **Rows / Columns**: 10,000 rows, 6 columns (5 features + 1 target).
- **Target**: `Performance Index` (continuous 0–100).
- **Encoding used**: `Extracurricular Activities` → `Yes = 0`, `No = 1`.

Dataset: https://www.kaggle.com/datasets/zzziadwaleed/student-performance

## Saved artifacts (after training)

- `Model/model.keras` – Trained Keras model.
- `Model/scaler.joblib` – `StandardScaler` used for normalization.
- `Model/training_history.png` – Loss/MAE vs. epochs.
- `Model/actual_vs_predicted.png` – Actual vs predicted scatter plot.
- `statistics_report.png` – Combined performance evaluation plots.

## Dependencies

Install via `requirements.txt`:

- numpy, pandas  
- scikit-learn  
- tensorflow / keras  
- matplotlib, seaborn  
- streamlit  
- joblib  



## How to run

From the project root:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and evaluate the model
python run_training.py

# 3. Generate statistical performance report
python generate_statistics.py

# 4. Launch the Streamlit web app
python -m streamlit run App/app.py
```

On Windows/PowerShell, using `python -m streamlit ...` avoids PATH issues with the `streamlit` command.

## Notes on the neural network

1. **Output activation**: `linear`, because this is a regression problem predicting a continuous value.
2. **Input shape**: 5, matching the five predictive features.
3. **Hidden layers**: ReLU activations are used for non-linearity and stable training.
