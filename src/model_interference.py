import pandas as pd
import joblib

print("Loading model...")

model = joblib.load("models/model_v1.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")

print("Model loaded successfully")

def predict_price(area, bedrooms, bathrooms,
                  age, location, property_type):

    data = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Age": [age],
        "Location": [location],
        "Property_Type": [property_type]
    })

    print("\nInput Data:")
    print(data)

    processed = preprocessor.transform(data)

    prediction = model.predict(processed)

    print("Raw Prediction:", prediction)

    return prediction[0]


price = predict_price(
    area=2500,
    bedrooms=3,
    bathrooms=2,
    age=10,
    location="City Center",
    property_type="House"
)

print(f"\nPredicted Price: ₹{price:,.2f}")