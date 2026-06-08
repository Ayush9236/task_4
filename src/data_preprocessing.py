import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

# Load dataset
df = pd.read_csv("data/raw/house_prices (2).csv")

# Remove ID column
df = df.drop("Property_ID", axis=1)

# Features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Numerical and categorical columns
numerical_features = [
    "Area",
    "Bedrooms",
    "Bathrooms",
    "Age"
]

categorical_features = [
    "Location",
    "Property_Type"
]

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Fit preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Save preprocessing object
joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

print("Preprocessing completed")
print("Train shape:", X_train_processed.shape)
print("Test shape:", X_test_processed.shape)