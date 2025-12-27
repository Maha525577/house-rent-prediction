import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("House_Rent_Dataset.csv")

# Features & target
X = df.drop("Rent", axis=1)
y = df["Rent"]

# Categorical & Numerical columns
cat_cols = X.select_dtypes(include="object").columns
num_cols = X.select_dtypes(exclude="object").columns

# Encoder
encoder = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

# Scale AFTER encoding
scaler = StandardScaler(with_mean=False)

# Model
model = LinearRegression()

# Pipeline
X_encoded = encoder.fit_transform(X)
X_scaled = scaler.fit_transform(X_encoded)
model.fit(X_scaled, y)

# Save files
pickle.dump(model, open("rent_model.pkl", "wb"))
pickle.dump(encoder, open("encoder.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model, Encoder, Scaler saved successfully")
