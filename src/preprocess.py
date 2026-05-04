import pandas as pd
import numpy as np
import re
import os

def convert_amount(amount_str):
    if pd.isna(amount_str) or 'Call for Price' in str(amount_str):
        return np.nan
    amount_str = str(amount_str).replace(',', '').strip()
    match = re.search(r'([\d.]+)\s*(Lac|Cr)?', amount_str)
    if not match: return np.nan
    val = float(match.group(1))
    unit = match.group(2)
    if unit == 'Lac': return val * 100_000
    elif unit == 'Cr': return val * 10_000_000
    return val

def clean_area(area_str):
    if pd.isna(area_str): return np.nan
    match = re.search(r'([\d.]+)', str(area_str))
    return float(match.group(1)) if match else np.nan

def parse_floor(floor_str):
    if pd.isna(floor_str): return np.nan, np.nan
    floor_str = str(floor_str).lower()
    parts = floor_str.split(' out of ')
    f_num = parts[0].strip()
    if 'ground' in f_num: level = 0
    elif 'basement' in f_num: level = -1
    else:
        num_match = re.search(r'\d+', f_num)
        level = int(num_match.group()) if num_match else np.nan
    total = np.nan
    if len(parts) > 1:
        total_match = re.search(r'\d+', parts[1])
        total = int(total_match.group()) if total_match else np.nan
    return level, total

def clean_count(val):
    if pd.isna(val): return np.nan
    if '>' in str(val): return 11
    try: return float(val)
    except: return np.nan

def run_preprocessing(raw_path, output_path):
    print("Loading raw data...")
    df = pd.read_csv(raw_path)
    
    # 1. Basic Cleaning
    df.drop(columns=['Dimensions', 'Plot Area', 'Index'], inplace=True, errors='ignore')
    df['Amount_INR'] = df['Amount(in rupees)'].apply(convert_amount)
    df['Carpet_Area_Num'] = df['Carpet Area'].apply(clean_area)
    df['Super_Area_Num'] = df['Super Area'].apply(clean_area)
    
    floor_data = df['Floor'].apply(parse_floor)
    df['Floor_Level'] = [x[0] for x in floor_data]
    df['Total_Floors'] = [x[1] for x in floor_data]
    
    df['BHK'] = df['Title'].str.extract(r'(\d+)\s*BHK').astype(float)
    df['Bathroom_Num'] = df['Bathroom'].apply(clean_count)
    df['Balcony_Num'] = df['Balcony'].apply(clean_count)

    # 2. Refining
    print("Refining data (dropping duplicates and handling missing values)...")
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['Amount_INR', 'BHK'], inplace=True)
    
    df['Final_Area'] = df['Carpet_Area_Num'].fillna(df['Super_Area_Num'])
    df.dropna(subset=['Final_Area'], inplace=True)
    
    df['Bathroom_Num'] = df.groupby('BHK')['Bathroom_Num'].transform(lambda x: x.fillna(x.median())).fillna(2)
    df['Balcony_Num'] = df.groupby('BHK')['Balcony_Num'].transform(lambda x: x.fillna(x.median())).fillna(1)

    # 3. Outlier Removal
    print("Removing outliers...")
    df = df[(df['Amount_INR'] >= 500000) & (df['Amount_INR'] <= 500000000)]
    df = df[(df['Final_Area'] >= 150) & (df['Final_Area'] <= 20000)]
    df = df[(df['BHK'] >= 1) & (df['BHK'] <= 10)]

    # 4. Final selection
    cat_cols = ['Furnishing', 'Transaction', 'Ownership', 'facing']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.capitalize().replace('Nan', 'Unknown')

    cols_to_drop = [
        'Amount(in rupees)', 'Price (in rupees)', 'Carpet Area', 'Super Area', 
        'Carpet_Area_Num', 'Super_Area_Num', 'Floor', 'Bathroom', 'Balcony',
        'Society', 'Car Parking', 'Description', 'Title'
    ]
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    
    df.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to: {output_path}")

if __name__ == "__main__":
    raw_csv = r'd:\Projects\All Algorithems\Regression_from_Scratch\data\raw\house_prices.csv'
    processed_csv = r'd:\Projects\All Algorithems\Regression_from_Scratch\data\processed\house_prices_final.csv'
    run_preprocessing(raw_csv, processed_csv)
