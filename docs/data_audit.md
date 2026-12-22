# Raw Orders Data Audit

**Dataset shape:** (4080, 21)

## Column Data Types

| Column | Data Type |
| --- | --- |
| order_id | object |
| customer_id | object |
| order_date | object |
| order_hour | int64 |
| city | object |
| city_tier | object |
| cuisine_category | object |
| membership_level | object |
| payment_mode | object |
| weather | object |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

## Missing Values

| Column | Missing Count |
| --- | --- |
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

## Fully Duplicated Rows

80

## Numeric Summary

| index | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 3911.0 | 3885.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 |
| mean | 17.283 | 3.589 | 397.344 | 4.132 | 36.512 | 50.958 | 4.084 | 40.798 | 557.574 | 10.913 | 370.72 | 0.107 |
| std | 3.78 | 1.584 | 370.4 | 2.369 | 9.917 | 18.84 | 0.492 | 13.889 | 293.422 | 5.775 | 184.174 | 0.309 |
| min | 10.0 | 1.0 | 95.0 | 0.4 | 15.0 | 13.0 | 2.5 | 18.0 | 3.0 | 1.0 | 156.0 | 0.0 |
| 25% | 14.0 | 2.0 | 244.75 | 2.4 | 29.0 | 39.0 | 3.7 | 28.0 | 417.75 | 5.0 | 262.0 | 0.0 |
| 50% | 18.0 | 3.0 | 312.0 | 3.7 | 35.0 | 49.0 | 4.1 | 41.0 | 588.0 | 13.0 | 298.5 | 0.0 |
| 75% | 20.0 | 5.0 | 430.0 | 5.4 | 42.0 | 59.0 | 4.4 | 53.0 | 755.0 | 15.0 | 355.0 | 0.0 |
| max | 23.0 | 9.0 | 8874.0 | 14.0 | 80.0 | 290.0 | 5.0 | 65.0 | 1309.0 | 22.0 | 963.0 | 1.0 |


## Data Cleaning Decisions

- Exact duplicate rows were removed, keeping the first occurrence.
- Missing values in `restaurant_rating` and `customer_age` were filled using their respective medians. Median was chosen because it is less affected by extreme values than the mean.
- The `order_date` column was converted to datetime using the explicit format `%d-%m-%Y`.
- IQR method identified 410 outliers in `order_value_inr`. These were not deleted because high-value orders may be genuine transactions. Instead, they were flagged using the Boolean column `is_high_value_order`.

### Cleaning Validation

- Final rows: 4,000
- Missing values: 0
- Duplicate order IDs: 0
- High-value outliers flagged: 410


## Feature Engineering

### Date-time Features
- `order_month`: Month extracted from order_date.
- `order_dayofweek`: Day of the week (Monday=0, Sunday=6).
- `is_weekend`: True for Saturday and Sunday.

### Derived Features
- `delay_min` = actual_delivery_min - promised_eta_min
- `delay_ratio` = delay_min / promised_eta_min
- `value_per_item` = order_value_inr / items_count

### Distance Bands
Manually selected bin edges: [0, 2, 5, 8, 11, 15].
Labels: Very Short, Short, Medium, Long, Very Long.
All 4,000 orders were assigned a distance band.

### Membership Ordinal Encoding
- Basic = 0
- Silver = 1
- Gold = 2

Alphabetical integer encoding would place Gold before Silver, which would misrepresent the actual membership hierarchy. Therefore, an explicit mapping was used to preserve Basic < Silver < Gold.

### One-Hot Encoding
One-hot encoding was applied to city_tier, cuisine_category, payment_mode and weather.

### Scaling Decision
Scaling is deferred to Part B and will be fitted on training data only, then applied to the test data. This prevents information from the test set from influencing the scaling parameters and avoids data leakage.

Known simplification: Cleaning and segmentation statistics in Parts A and B are computed using all rows by design.

### Feature Engineering Output
- Rows: 4,000
- Columns: 40
- Missing values: 0
- Missing distance bands: 0
