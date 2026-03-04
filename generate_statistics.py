"""
EduPerformance - Statistical Representation for Performance Evaluation
Generates visualizations and metrics for model assessment.
"""
import os
os.environ['MPLBACKEND'] = 'Agg'
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data", "Student_Performance.csv")
MODEL_DIR = os.path.join(BASE_DIR, "Model")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
MODEL_PATH = os.path.join(MODEL_DIR, "model.keras")
OUTPUT_PATH = os.path.join(BASE_DIR, "statistics_report.png")

def main():
    print("Generating statistical representation...")
    
    # Load data
    data = pd.read_csv(DATA_PATH)
    data['Extracurricular Activities'] = data['Extracurricular Activities'].replace({"Yes": 0, "No": 1})
    x = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    scaler = joblib.load(SCALER_PATH)
    X_test_scaled = scaler.transform(X_test)
    
    model = load_model(MODEL_PATH)
    y_pred = model.predict(X_test_scaled, verbose=0).flatten()
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Residuals
    residuals = y_test - y_pred
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('NN-Predict: Performance Evaluation & Statistical Representation', fontsize=14, fontweight='bold')
    
    # 1. Actual vs Predicted scatter
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.4, s=15, c='steelblue', edgecolors='none')
    ax1.plot([0, 100], [0, 100], 'r--', lw=2, label='Perfect prediction')
    ax1.set_xlabel('Actual Performance Index')
    ax1.set_ylabel('Predicted Performance Index')
    ax1.set_title('1. Actual vs Predicted')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    
    # 2. Residuals distribution
    ax2 = axes[0, 1]
    ax2.hist(residuals, bins=40, color='steelblue', edgecolor='white', alpha=0.8)
    ax2.axvline(0, color='red', linestyle='--', lw=2)
    ax2.set_xlabel('Residual (Actual - Predicted)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('2. Residual Distribution')
    ax2.grid(True, alpha=0.3)
    
    # 3. Metrics bar chart
    ax3 = axes[1, 0]
    metrics = ['MSE', 'RMSE', 'MAE', 'R²']
    values = [mse, rmse, mae, r2]
    colors = ['#e74c3c', '#e67e22', '#f39c12', '#27ae60']
    bars = ax3.bar(metrics, values, color=colors, edgecolor='black', linewidth=1)
    ax3.set_ylabel('Value')
    ax3.set_title('3. Performance Metrics')
    ax3.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    # 4. Residuals vs Predicted
    ax4 = axes[1, 1]
    ax4.scatter(y_pred, residuals, alpha=0.4, s=15, c='steelblue', edgecolors='none')
    ax4.axhline(0, color='red', linestyle='--', lw=2)
    ax4.set_xlabel('Predicted Performance Index')
    ax4.set_ylabel('Residual')
    ax4.set_title('4. Residuals vs Predicted (Homoscedasticity)')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Statistics report saved to {OUTPUT_PATH}")
    print("\n--- Metrics Summary ---")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R²:   {r2:.4f}")
    print(f"Residual mean: {np.mean(residuals):.4f}")
    print(f"Residual std:  {np.std(residuals):.4f}")

if __name__ == "__main__":
    main()
