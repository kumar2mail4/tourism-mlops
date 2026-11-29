"""Register the dataset: validate the expected columns and print a summary."""
import sys
import pandas as pd

# Columns the rest of the pipeline depends on (from the data dictionary).
EXPECTED = ["CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch",
            "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
            "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport",
            "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation",
            "MonthlyIncome"]

# Load the CSV from the repository data folder.
df = pd.read_csv("data/tourism.csv")

# Fail fast if any expected column is missing.
missing = [c for c in EXPECTED if c not in df.columns]
if missing:
    sys.exit(f"Validation failed. Missing columns: {missing}")

# Print a short summary for the logs.
print("Validation passed: all expected columns are present")
print("Shape (rows, columns):", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nTarget distribution (ProdTaken):\n", df["ProdTaken"].value_counts(normalize=True))
print("\nDescriptive statistics:\n", df.describe(include="all").T)
