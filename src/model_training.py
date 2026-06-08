import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("data/raw/house_prices (2).csv")

df = df.drop("Property_ID", axis=1)

X = df.drop("Price", axis=1)
y = df["Price"]

# -------------------------
# Preprocessing
# -------------------------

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# -------------------------
# Models
# -------------------------

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

best_model = None
best_r2 = -999

# -------------------------
# Training Loop
# -------------------------

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 40)
    print(name)
    print("=" * 40)

    print("MAE :", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2  :", round(r2, 4))

    if r2 > best_r2:
        best_r2 = r2
        best_model = model

# -------------------------
# Save Best Model
# -------------------------

joblib.dump(
    best_model,
    "models/model_v1.pkl"
)

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

print("\nBest Model Saved Successfully")
import matplotlib.pyplot as plt
import pandas as pd

# Feature names after encoding
feature_names = preprocessor.get_feature_names_out()

# Feature importance from Gradient Boosting
importance = best_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Features:")
print(importance_df.head(10))

# Plot
plt.figure(figsize=(10,6))

plt.barh(
    importance_df["Feature"][:10],
    importance_df["Importance"][:10]
)

plt.title("Top 10 Feature Importance")
plt.xlabel("Importance")

plt.tight_layout()

plt.savefig("models/feature_importance.png")

plt.show()