# Traffic Demand Prediction

## Overview

Traffic demand prediction is an important problem in intelligent transportation systems. This project predicts traffic demand using location information, road characteristics, weather conditions, temperature, and time-related features.

A complete machine learning pipeline was developed, including data preprocessing, feature engineering, model training, and evaluation. Multiple regression models were compared, and the best-performing model was selected for final predictions.

---

## Problem Statement

The objective is to predict traffic demand based on:

* Location information (Geohash)
* Road characteristics
* Weather conditions
* Temperature
* Time of day

Accurate traffic demand forecasting can help improve transportation planning, traffic management, and resource allocation.

---

## Dataset Features

| Feature       | Description                      |
| ------------- | -------------------------------- |
| geohash       | Encoded location identifier      |
| RoadType      | Type of road                     |
| NumberofLanes | Number of lanes                  |
| LargeVehicles | Large vehicle access information |
| Landmarks     | Nearby landmarks                 |
| Weather       | Weather condition                |
| Temperature   | Ambient temperature              |
| timestamp     | Time of observation              |
| demand        | Target variable                  |

---

## Data Preprocessing

### Missing Value Handling

Missing values were handled using feature-based imputation strategies instead of simple averages.

#### RoadType

* Filled using location information (`geohash`)
* Filled using road characteristics
* Remaining values filled using mode

#### Weather

* Filled using the most common weather condition within the same location

#### Temperature

Filled hierarchically using:

1. Same location and weather
2. Same location
3. Same weather
4. Dataset median

This approach preserved realistic traffic patterns within the dataset.

---

## Feature Engineering

### Time Feature Creation

The timestamp feature was transformed into a continuous numerical variable:

```python
time_in_hours = hour + minute / 60
```

Examples:

* 08:30 → 8.50
* 14:15 → 14.25

### Categorical Encoding

The following categorical features were encoded using Label Encoding:

* geohash
* RoadType
* LargeVehicles
* Landmarks
* Weather

---

## Models Evaluated

### XGBoost Regressor

* n_estimators = 500
* learning_rate = 0.05
* max_depth = 6

### Extra Trees Regressor

* n_estimators = 500

### Random Forest Regressor

* n_estimators = 300
* random_state = 42

---

## Model Performance

| Model         | R² Score |
| ------------- | -------- |
| XGBoost       | ~0.86    |
| Extra Trees   | ~0.91    |
| Random Forest | ~0.94    |

### Best Model

**Random Forest Regressor** achieved the highest performance and was selected as the final model.

---

## Feature Importance

Feature importance analysis was performed using the Random Forest model to identify the most influential factors affecting traffic demand.

Key contributing factors include:

* Location (Geohash)
* Road Type
* Time of Day
* Weather Conditions
* Temperature

---

## Project Structure

```text
Traffic-Demand-Prediction/
│
├── demand_prediction_github_ready.py
├── demand_prediction5.ipynb
├── Traffic Demand Prediction.pdf
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Conclusion

This project demonstrates an end-to-end machine learning workflow for traffic demand forecasting. After evaluating multiple algorithms, Random Forest Regressor achieved the best performance with an R² score of approximately **0.94**, making it the final model used for prediction.
