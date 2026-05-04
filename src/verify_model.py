import numpy as np
import joblib
import os
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Paths
data_dir = r'd:\Projects\All Algorithems\Regression_from_Scratch\data\splits'
model_path = r'd:\Projects\All Algorithems\Regression_from_Scratch\models\linear_model.joblib'

def verify():
    print("--- VERIFYING 'FROM SCRATCH' MODEL ---")
    
    # 1. Load Data
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy')).reshape(-1, 1)
    y_test = np.load(os.path.join(data_dir, 'y_test.npy')).reshape(-1, 1)

    # 2. Load Scratch Model
    scratch_params = joblib.load(model_path)
    weights = scratch_params['weights']
    bias = scratch_params['bias']

    # Predict using scratch weights
    y_pred_scratch = np.dot(X_test, weights) + bias
    r2_scratch = r2_score(y_test, y_pred_scratch)
    
    print(f"Scratch Model R2 Score: {r2_scratch:.4f}")

    # 3. Compare with Scikit-Learn (Gold Standard)
    print("\n--- COMPARING WITH SCIKIT-LEARN RIDGE ---")
    # Using alpha=0.1 to match our lambda_reg=0.1
    # Note: sklearn's alpha is usually divided by n_samples in some formulations, 
    # but for a quick check, this is close.
    sk_model = Ridge(alpha=0.1) 
    sk_model.fit(X_train, y_train)
    y_pred_sk = sk_model.predict(X_test)
    r2_sk = r2_score(y_test, y_pred_sk)

    print(f"Scikit-Learn R2 Score:  {r2_sk:.4f}")
    
    diff = abs(r2_sk - r2_scratch)
    print(f"Difference:            {diff:.6f}")

    if diff < 0.01:
        print("\n[SUCCESS] The 'from scratch' model is performing identically to Scikit-Learn!")
    else:
        print("\n[WARNING] There is a discrepancy. Check learning rate or epochs.")

    # 4. Show a few real-world examples
    print("\n--- SAMPLE PREDICTIONS (Back-transformed from Log) ---")
    # Pick 5 random indices from test set
    indices = np.random.choice(len(y_test), 5, replace=False)
    
    for idx in indices:
        actual_log = y_test[idx][0]
        pred_log = y_pred_scratch[idx][0]
        
        actual_price = np.expm1(actual_log)
        pred_price = np.expm1(pred_log)
        
        error_pct = abs(actual_price - pred_price) / actual_price * 100
        print(f"Actual: INR {actual_price:12,.0f} | Predicted: INR {pred_price:12,.0f} | Error: {error_pct:5.1f}%")

if __name__ == "__main__":
    verify()
