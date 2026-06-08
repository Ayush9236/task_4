# House Price Prediction System

## Project Overview

This project implements an end-to-end machine learning solution for predicting house prices based on property characteristics.

The system includes:

* Data preprocessing
* Feature engineering
* Multiple machine learning models
* Model evaluation
* Feature importance analysis
* Model persistence
* Flask web deployment

---

## Dataset

Features:

* Area
* Bedrooms
* Bathrooms
* Age
* Location
* Property Type

Target:

* Price

Dataset Size:

* 300 records

---

## Machine Learning Models

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

---

## Model Evaluation

| Model             | MAE    | RMSE   | R²     |
| ----------------- | ------ | ------ | ------ |
| Linear Regression | 218836 | 290763 | 0.9406 |
| Random Forest     | 143618 | 193870 | 0.9738 |
| Gradient Boosting | 100859 | 147501 | 0.9847 |

Best Model:

Gradient Boosting Regressor

---

## Feature Importance

Most important features:

1. Area
2. Location (City Center)
3. Location (Rural)
4. Location (Suburb)
5. Bedrooms

---

## Project Structure

data/
notebooks/
src/
models/
tests/
config/
templates/
static/

---

## Deployment

Run:

python src/web_app.py

Open:

http://127.0.0.1:5000

---

## Author

Ayush Pratap
