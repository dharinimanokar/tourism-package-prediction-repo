# =========================================================================
# COMPONENT: DATASET REGISTRATION AND VALIDATION
# =========================================================================
import os
import pandas as pd
RAW_PATH = "tourism_package_prediction/data/tourism.csv"

# Ensure the dataset was successfully populated on local storage
if not os.path.exists(RAW_PATH):
    raise FileNotFoundError(f"Raw dataset not found at {RAW_PATH}. Please make sure the dataset is uploaded/copied there.")

df = pd.read_csv(RAW_PATH)

# Assert absolute structural schema integrity before committing to workflow steps
expected_columns = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome"
]

missing = [c for c in expected_columns if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))
print("Target (ProdTaken) distribution:")
print(df["ProdTaken"].value_counts(dropna=False))
