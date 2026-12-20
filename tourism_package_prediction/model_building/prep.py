import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_package_prediction/data/tourism.csv")

# Cleaning: drop identifier/index columns, duplicates, and fix inconsistent labels
df = df.drop(columns=[c for c in ["CustomerID", "Unnamed: 0"] if c in df.columns])
df = df.drop_duplicates()
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})  # check df["Gender"].unique() first

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)
print("Cleaned rows:", len(df), "| train:", len(Xtrain), "| test:", len(Xtest))

print("Data prepared: train/test splits written.")
print("Type values kept as:", sorted(X["Type"].unique()))
