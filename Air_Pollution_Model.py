# -*- coding: utf-8 -*-
"""
Air Pollution Prediction Model Training Script
Reg No: 25RP18524
Names: NTAKIRUTIMANA Patrick
Institution: RP Tumba | ETT B-Tech 2025–2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle
import warnings

warnings.filterwarnings('ignore')

# ---- Load Data ----
df = pd.read_csv('pollution.csv')
print("✅ Data loaded successfully:", df.shape)

# ---- Encode Categorical Columns ----
categorical_cols = [
    'Country', 'City', 'AQI Category',
    'CO AQI Category', 'Ozone AQI Category',
    'NO2 AQI Category', 'PM2.5_AQI_Category'
]

for col in categorical_cols:
    df[col] = df[col].astype('category').cat.codes

# ---- Split Features and Target ----
X = df.drop(columns=['PM2.5_AQI_Category', 'Country', 'City'])
y = df['PM2.5_AQI_Category']

# ---- Split Dataset ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

# ---- Train Model ----
Air_Pollution_Model = RandomForestRegressor(random_state=42)
Air_Pollution_Model.fit(X_train, y_train)

# ---- Evaluate ----
train_score = Air_Pollution_Model.score(X_train, y_train)
test_score = Air_Pollution_Model.score(X_test, y_test)
print(f" Training Accuracy: {train_score:.6f}")
print(f" Test Accuracy: {test_score:.6f}")

# ---- Save Model ----
with open('Air_Pollution_Model.pkl', 'wb') as file:
    pickle.dump(Air_Pollution_Model, file)

print(" Model saved successfully as 'Air_Pollution_Model.pkl'.")

# ---- Optional: Visualization ----
plt.figure(figsize=(8, 6))
df.hist(figsize=(10, 8))
plt.suptitle("Data Distribution")
plt.show()
