from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)

# Load model and preprocessor
model = joblib.load("models/model_v1.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        area = float(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        age = int(request.form["age"])

        location = request.form["location"]
        property_type = request.form["property_type"]

        # Input Validation
        if area <= 0:
            raise ValueError("Area must be greater than 0")

        if bedrooms <= 0:
            raise ValueError("Bedrooms must be greater than 0")

        if bathrooms <= 0:
            raise ValueError("Bathrooms must be greater than 0")

        if age < 0:
            raise ValueError("Age cannot be negative")

        data = pd.DataFrame({
            "Area": [area],
            "Bedrooms": [bedrooms],
            "Bathrooms": [bathrooms],
            "Age": [age],
            "Location": [location],
            "Property_Type": [property_type]
        })

        processed = preprocessor.transform(data)
        prediction = model.predict(processed)[0]

        return render_template(
            "index.html",
            prediction=f"₹{prediction:,.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}"
        )


# API Endpoint for Model Serving
@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()

        input_df = pd.DataFrame({
            "Area": [data["area"]],
            "Bedrooms": [data["bedrooms"]],
            "Bathrooms": [data["bathrooms"]],
            "Age": [data["age"]],
            "Location": [data["location"]],
            "Property_Type": [data["property_type"]]
        })

        processed = preprocessor.transform(input_df)
        prediction = model.predict(processed)[0]

        return jsonify({
            "success": True,
            "predicted_price": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(debug=True)