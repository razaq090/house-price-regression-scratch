import os
import sys

# Adding src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocess import run_preprocessing
from features import engineer_features
from model import main as train_model

def run_pipeline():
    print("=== HOUSE PRICE PREDICTION PIPELINE ===")
    
    # 1. Preprocessing
    raw_data = r'data\raw\house_prices.csv'
    processed_data = r'data\processed\house_prices_final.csv'
    
    if not os.path.exists(processed_data):
        print("\n--- Phase 1: Preprocessing ---")
        run_preprocessing(raw_data, processed_data)
    else:
        print("\n--- Phase 1: Preprocessing Skipped (Already exists) ---")

    # 2. Feature Engineering
    print("\n--- Phase 2: Feature Engineering ---")
    engineer_features()

    # 3. Model Training
    print("\n--- Phase 3: Model Training (From Scratch) ---")
    train_model()
    
    print("\nPipeline execution complete!")

if __name__ == "__main__":
    run_pipeline()
