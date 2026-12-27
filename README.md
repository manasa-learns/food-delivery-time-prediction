# Food Delivery Time Estimator (Flask + scikit-learn)

A web app that predicts food delivery time for orders in Indian cities.
Pick the restaurant and customer on a map and get the estimated minutes,
a likely range, and the effect of traffic, weather and festivals.
It also has a JSON API at `/predict`.

## Screenshots
<img width="1000" height="480" alt="app-screenshot" src="https://github.com/user-attachments/assets/5c2fbafe-f14b-4355-85a7-6a71f8eee947" />


## Data setup (needed before running)
The data file is not included because its sharing terms are unclear.

1. Open [Vikranth3140/Food-Delivery-Time-Prediction](https://github.com/Vikranth3140/Food-Delivery-Time-Prediction).
2. Download `datasets/new/train.csv`.
3. Save it in this project as `data/orders.csv`.

The data comes from [Kaggle](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset).
Check its terms before using it.

## Run on Windows
Needs Python 3.10 or newer. The map needs internet; typed coordinates work without it.

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000. The first run trains the model.
On macOS or Linux, use `python3` and `source .venv/bin/activate`.
Tests: `python -m pytest`

## Results (7,613 unseen orders, average error in minutes)
| Method | Error |
|---|---|
| Always guess the average | 7.60 |
| Model without distance | 3.74 |
| Model with corrected distance | 3.05 |

The low-to-high range (10th to 90th percentile) contained the true time 77% of the time.

## Sources and changes
* [samagra44/Zomato_Delivery_Time_Prediction](https://github.com/samagra44/Zomato_Delivery_Time_Prediction)
  (commit 06b75e7, Apache 2.0): the starting idea and input fields. Its distance formula returned
  about 20,000 km for almost every order.
* [Vikranth3140/Food-Delivery-Time-Prediction](https://github.com/Vikranth3140/Food-Delivery-Time-Prediction)
  (commit 00342c4, MIT): source of the order data.

The application code is rewritten: correct haversine distance, removal of 3,304 orders without a
location, map input, time range, what-if effects, validation, JSON API and tests.
License copies are in `licenses/`.

## Limitations
The orders date from 11 February to 6 April 2022. Distance is straight-line, not by road.
