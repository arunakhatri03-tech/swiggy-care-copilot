# Exploratory Data Analysis (EDA)

## 1. Five-number summary

|                      |   Minimum |     Q1 |   Median |    Q3 |   Maximum |
|:---------------------|----------:|-------:|---------:|------:|----------:|
| order_value_inr      |      95   | 244.75 |    312   | 430   |      8874 |
| delivery_distance_km |       0.4 |   2.4  |      3.7 |   5.4 |        14 |
| actual_delivery_min  |      13   |  39    |     49   |  59   |       290 |
| restaurant_rating    |       2.5 |   3.7  |      4.1 |   4.4 |         5 |

## 2. Outlier analysis (1.5 × IQR rule)

| Column               |   Lower fence |   Upper fence |   Outlier count |
|:---------------------|--------------:|--------------:|----------------:|
| order_value_inr      |       -33.125 |       707.875 |             421 |
| delivery_distance_km |        -2.1   |         9.9   |             106 |
| actual_delivery_min  |         9     |        89     |             108 |
| restaurant_rating    |         2.65  |         5.45  |              13 |

## 3. Skewness

|                      |   Skewness |
|:---------------------|-----------:|
| order_value_inr      |     12.342 |
| actual_delivery_min  |      2.629 |
| delivery_distance_km |      1.059 |
| restaurant_rating    |     -0.139 |

`order_value_inr` is the most skewed column. Its large positive skewness indicates a long right tail caused by some unusually high values.

## 4. Correlation with refund_requested

|                      |   Correlation |
|:---------------------|--------------:|
| actual_delivery_min  |      0.334324 |
| restaurant_rating    |     -0.120365 |
| order_hour           |      0.076916 |
| items_count          |      0.051157 |
| orders_last_90d      |     -0.03367  |
| avg_order_value_inr  |      0.033371 |
| delivery_distance_km |      0.019707 |
| promised_eta_min     |      0.017014 |
| customer_tenure_days |     -0.015389 |
| customer_age         |     -0.006183 |
| order_value_inr      |      0.000405 |

Correlation indicates association, not causation.

## 5. Refund rate by city tier (%)

| city_tier   |   Refund rate (%) |
|:------------|------------------:|
| Metro       |             10.06 |
| Tier-2      |             13.13 |

## 6. Refund rate by payment mode (%)

| payment_mode     |   Refund rate (%) |
|:-----------------|------------------:|
| Card             |             10.95 |
| Cash on Delivery |             12.07 |
| UPI              |             10.01 |
| Wallet           |             11.48 |

## 7. Refund rate by weather (%)

| weather   |   Refund rate (%) |
|:----------|------------------:|
| Clear     |              9.79 |
| Rain      |             14.47 |
