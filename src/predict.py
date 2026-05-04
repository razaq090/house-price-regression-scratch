import numpy as np
import joblib
import os
import pandas as pd

# Paths
data_dir = r'd:\Projects\All Algorithems\Regression_from_Scratch\data\splits'
model_path = r'd:\Projects\All Algorithems\Regression_from_Scratch\models\linear_model.joblib'

def predict_user_house():
    print("\n--- HOUSE PRICE PREDICTOR (FROM SCRATCH) ---")
    
    # 1. Load Model and Preprocessing Tools
    if not os.path.exists(model_path):
        print("Error: Model not found. Please run main.py first.")
        return

    model_params = joblib.load(model_path)
    weights = model_params['weights']
    bias = model_params['bias']
    
    scaler = joblib.load(os.path.join(data_dir, 'scaler.joblib'))
    location_mapping = joblib.load(os.path.join(data_dir, 'location_mapping.joblib'))
    feature_names = joblib.load(os.path.join(data_dir, 'feature_names.joblib'))

    print("Please enter the property details:")
    
    try:
        area = float(input("Enter Area in sqft (e.g., 1000): "))
        bhk = float(input("Enter BHK (e.g., 2): "))
        bathrooms = float(input("Enter Number of Bathrooms (e.g., 2): "))
        balcony = float(input("Enter Number of Balconies (e.g., 1): "))
        floor = float(input("Enter Floor Level (e.g., 5): "))
        total_floors = float(input("Enter Total Floors in Building (e.g., 10): "))
        location = input("Enter Location (e.g., thane, andheri): ").lower().strip()
        furnishing = input("Enter Furnishing (Furnished, Semi-furnished, Unfurnished): ").capitalize().strip()
        
        # 2. Preprocess Input
        # Log Area
        log_area = np.log1p(area)
        
        # Relative Floor
        relative_floor = floor / max(total_floors, 1)
        
        # Location Encoding
        # If location not found, use the global mean of the location mapping
        loc_encoded = location_mapping.get(location, location_mapping.mean())
        
        # Furnishing Dummies
        furnish_semi = 1.0 if furnishing == "Semi-furnished" else 0.0
        furnish_un = 1.0 if furnishing == "Unfurnished" else 0.0
        
        # Assemble feature vector in the CORRECT order
        # ['Log_Area', 'BHK', 'Bathroom_Num', 'Balcony_Num', 'Floor_Level', 'Total_Floors', 'Relative_Floor', 'Location_Encoded', 'Furnish_Semi-furnished', 'Furnish_Unfurnished']
        input_data = np.array([[
            log_area, bhk, bathrooms, balcony, floor, total_floors, relative_floor, loc_encoded, furnish_semi, furnish_un
        ]])
        
        # Scaling
        input_scaled = scaler.transform(input_data)
        
        # 3. Predict (Log Price)
        log_price_pred = np.dot(input_scaled, weights) + bias
        
        # 4. Back-transform
        final_price = np.expm1(log_price_pred[0][0])
        
        print("\n" + "="*40)
        print(f"ESTIMATED PRICE: INR {final_price:,.0f}")
        print("="*40)
        
    except ValueError:
        print("Invalid input. Please enter numbers for area, BHK, etc.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    predict_user_house()
