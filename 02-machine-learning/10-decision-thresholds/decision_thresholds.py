from pathlib import Path

import pandas as pd

csv_path = Path(__file__).parent / "machine_predictions.csv"

df = pd.read_csv(csv_path)

# threshold = 0.5

# df['prediction'] = (df['failure_probability'] >= threshold).astype(int)

# print(df.head())

# # we have failure = 1, No failure = 0

# false_alarms = (df["prediction"] == 1) & (df["actual_failure"] == 0)
# missed_failures = (df["prediction"] == 0) & (df["actual_failure"] == 1)

# print("False alarms : ", false_alarms.sum())
# print("Missed failures : ", missed_failures.sum())


# cost_per_false_alarm = 100
# cost_per_missed_failure = 1000

# false_alarm_cost = false_alarms.sum() * cost_per_false_alarm
# missed_failure_cost = missed_failures.sum() * cost_per_missed_failure
# total_cost = false_alarm_cost + missed_failure_cost
# print("Threshold: ", threshold)
# print("Total cost: ", total_cost)

best_threshold = None
lowest_cost = None
for threshold in [0.50, 0.49, 0.28]:
    df['prediction'] = (df['failure_probability'] >= threshold).astype(int)
    # we have failure = 1, No failure = 0
    false_alarms = (df["prediction"] == 1) & (df["actual_failure"] == 0)
    missed_failures = (df["prediction"] == 0) & (df["actual_failure"] == 1)

    cost_per_false_alarm = 100
    cost_per_missed_failure = 1000

    false_alarm_cost = false_alarms.sum() * cost_per_false_alarm
    missed_failure_cost = missed_failures.sum() * cost_per_missed_failure
    total_cost = false_alarm_cost + missed_failure_cost
    # print("Threshold: ", threshold)
    # print("Total cost: ", total_cost)
    if lowest_cost == None or total_cost < lowest_cost:
        lowest_cost = total_cost
        best_threshold = threshold

print("Best threshold: ", best_threshold)
print("Lowest cost: ", lowest_cost)
