"""
EduPerformance - Student Performance Prediction
Training and Evaluation Script
"""
import os
os.environ['MPLBACKEND'] = 'Agg'  # Non-interactive backend for headless execution
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# TensorFlow/Keras
import keras
from keras.models import Sequential
from keras.layers import Dense

# Set paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data", "Student_Performance.csv")
MODEL_DIR = os.path.join(BASE_DIR, "Model")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
MODEL_PATH = os.path.join(MODEL_DIR, "model.keras")

def main():
    print("=" * 60)
    print("NN-Predict: Student Performance Prediction")
    print("=" * 60)
    
    # Load data
    print("\n[1] Loading dataset...")
    data = pd.read_csv(DATA_PATH)
    print(f"    Dataset shape: {data.shape}")
    print(f"    Columns: {list(data.columns)}")
    
    # Preprocess - Encode Extracurricular Activities (Yes=0, No=1)
    data['Extracurricular Activities'] = data['Extracurricular Activities'].replace({"Yes": 0, "No": 1})
    
    # Features and target
    x = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    print(f"\n[2] Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler for inference
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\n[3] Scaler saved to {SCALER_PATH}")
    
    # Build model
    print("\n[4] Building Neural Network...")
    model = Sequential([
        keras.layers.Dense(16, input_shape=(5,), activation='relu'),
        keras.layers.Dense(8, activation='relu'),
        keras.layers.Dense(1, activation='linear')
    ])
    model.compile(loss='mse', optimizer='adam', metrics=['mae'])
    model.summary()
    
    # Train
    print("\n[5] Training model (100 epochs)...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        verbose=1
    )
    
    # Save model
    model.save(MODEL_PATH)
    print(f"\n[6] Model saved to {MODEL_PATH}")
    
    # Evaluate
    print("\n[7] Evaluation on Test Set")
    print("-" * 40)
    y_pred = model.predict(X_test_scaled).flatten()
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"    MSE:  {mse:.4f}")
    print(f"    RMSE: {rmse:.4f}")
    print(f"    MAE:  {mae:.4f}")
    print(f"    R²:   {r2:.4f}")
    
    # Sample prediction
    print("\n[8] Sample Prediction Test")
    print("-" * 40)
    x_sample = [[9, 99, 1, 9, 5]]  # Hours=9, Prev=99, No Extracurr, Sleep=9, Papers=5
    x_sample_scaled = scaler.transform(x_sample)
    pred = model.predict(x_sample_scaled)[0][0]
    print(f"    Input: Hours=9, PrevScores=99, Extracurr=No, Sleep=9, Papers=5")
    print(f"    Predicted Performance Index: {pred:.2f}")
    
    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    axes[0].set_title('Model Loss (MSE)')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['mae'], label='Train MAE')
    axes[1].plot(history.history['val_mae'], label='Val MAE')
    axes[1].set_title('Model MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, "training_history.png")
    plt.savefig(plot_path, dpi=150)
    print(f"\n[9] Training history plot saved to {plot_path}")
    plt.close()
    
    # Actual vs Predicted scatter
    fig2, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.5, s=20)
    ax.plot([0, 100], [0, 100], 'r--', label='Perfect prediction')
    ax.set_xlabel('Actual Performance Index')
    ax.set_ylabel('Predicted Performance Index')
    ax.set_title('Actual vs Predicted Performance')
    ax.legend()
    ax.grid(True, alpha=0.3)
    scatter_path = os.path.join(MODEL_DIR, "actual_vs_predicted.png")
    plt.savefig(scatter_path, dpi=150)
    print(f"    Actual vs Predicted plot saved to {scatter_path}")
    plt.close()
    
    print("\n" + "=" * 60)
    print("Training and evaluation complete!")
    print("=" * 60)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'history': history.history
    }

if __name__ == "__main__":
    main()
