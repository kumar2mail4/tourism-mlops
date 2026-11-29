"""Clean the data, split it into train and test sets, and save them to artifacts/."""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the dataset from the repository data folder.
df = pd.read_csv("data/tourism.csv")

# Remove unnecessary columns:
#   - CustomerID is a unique identifier, not a predictor.
#   - "Unnamed: 0" is an index column created when the CSV was saved.
df = df.drop(columns=["CustomerID"], errors="ignore")
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

# Fix inconsistent category labels ("Fe Male" is a typo for "Female").
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

# Remove exact duplicate rows.
df = df.drop_duplicates()

# Separate features (X) from the target (y).
X, y = df.drop(columns="ProdTaken"), df["ProdTaken"]

# Stratified split keeps the same purchase ratio in train and test.
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Save the splits (features and target together) for the next stage.
os.makedirs("artifacts", exist_ok=True)
pd.concat([Xtr, ytr], axis=1).to_csv("artifacts/train.csv", index=False)
pd.concat([Xte, yte], axis=1).to_csv("artifacts/test.csv", index=False)
print("Train:", Xtr.shape, "| Test:", Xte.shape)
