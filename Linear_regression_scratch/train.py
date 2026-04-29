import pandas as pd
import pickle
from model import LinearRegressionScratch

# Load data
df = pd.read_csv("linear_regression_data.csv")

X = df["x"].values
y = df["y"].values

# Train model
model = LinearRegressionScratch()
model.fit(X, y)

# Save model
with open("my_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as my_model.pkl")