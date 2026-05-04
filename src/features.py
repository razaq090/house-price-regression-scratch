import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Paths
input_path = r'd:\Projects\All Algorithems\Regression_from_Scratch\data\processed\house_prices_final.csv'
output_dir = r'd:\Projects\All Algorithems\Regression_from_Scratch\data\splits'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def engineer_features():
    print("Starting Feature Engineering...")
    df = pd.read_csv(input_path)
    
    # 1. New Feature Creation
    print("Creating derived features...")
    # Relative Floor (Avoiding division by zero)
    df['Relative_Floor'] = df['Floor_Level'] / df['Total_Floors'].replace(0, 1)
    
    # Price per Sqft (Only for analysis/encoding, not as a direct input for prediction to avoid leakage)
    df['Price_per_sqft'] = df['Amount_INR'] / df['Final_Area']
    
    # 2. Log Transformation (To handle skewness in Price and Area)
    print("Applying log transformation...")
    df['Log_Amount'] = np.log1p(df['Amount_INR'])
    df['Log_Area'] = np.log1p(df['Final_Area'])
    
    # 3. Categorical Encoding (Location)
    # We will use Target Encoding (Mean Price) for Location to handle the 1000+ unique locations
    print("Encoding location via Target Encoding...")
    location_means = df.groupby('location')['Log_Amount'].mean()
    df['Location_Encoded'] = df['location'].map(location_means)
    
    # Save the mapping for future inference
    joblib.dump(location_means, os.path.join(output_dir, 'location_mapping.joblib'))

    # 4. Final Feature Selection
    features = [
        'Log_Area', 'BHK', 'Bathroom_Num', 'Balcony_Num', 
        'Floor_Level', 'Total_Floors', 'Relative_Floor', 'Location_Encoded'
    ]
    
    # Add dummy variables for Furnishing
    X = df[features].copy()
    furnish_dummies = pd.get_dummies(df['Furnishing'], prefix='Furnish', drop_first=True)
    X = pd.concat([X, furnish_dummies], axis=1)
    
    y = df['Log_Amount'] # We predict the Log of Price

    # Final Imputation to catch any remaining NaNs (e.g. from Relative_Floor or Floor_Level)
    print("Final imputation of missing features...")
    X = X.fillna(X.median())

    # 5. Train-Test Split
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 6. Feature Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 7. Save the processed data
    print("Saving processed data...")
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train_scaled)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test_scaled)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train.values)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test.values)
    
    # Save feature names for reference in model training
    joblib.dump(list(X.columns), os.path.join(output_dir, 'feature_names.joblib'))
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.joblib'))

    print(f"Feature Engineering complete!")
    print(f"Final feature count: {X_train_scaled.shape[1]}")
    print(f"Features used: {list(X.columns)}")

if __name__ == "__main__":
    engineer_features()
