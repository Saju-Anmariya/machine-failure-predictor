# Exploratory data analysis

- Rows: 10,000
- Failures: 339 (3.39%) - heavily imbalanced
- Missing values: 0

## Failure modes

| Mode | Count |
|---|---|
| TWF – Tool wear failure | 46 |
| HDF – Heat dissipation failure | 115 |
| PWF – Power failure | 95 |
| OSF – Overstrain failure | 98 |
| RNF – Random failure | 19 |

## Failure rate by machine quality type

| Type | Rows | Failure rate |
|---|---|---|
| L | 6,000 | 3.92% |
| M | 2,997 | 2.77% |
| H | 1,003 | 2.09% |

## Mean sensor values: normal vs failure

| Feature | No failure | Failure |
|---|---|---|
| air_temperature_k | 299.97 | 300.89 |
| process_temperature_k | 310.00 | 310.29 |
| rotational_speed_rpm | 1,540.26 | 1,496.49 |
| torque_nm | 39.63 | 50.17 |
| tool_wear_min | 106.69 | 143.78 |
| temp_diff_k | 10.02 | 9.40 |
| power_w | 6,244.55 | 7,282.82 |
| strain_min_nm | 4,213.84 | 7,187.94 |

## Key observations

- Fill in after looking at the figures (e.g. which features separate failures best).
