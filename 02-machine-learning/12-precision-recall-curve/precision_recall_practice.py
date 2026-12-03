from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

csv_path = Path(__file__).parent / "machine_predictions.csv"
df = pd.read_csv(csv_path)

actual = df["actual_failure"]
scores = df["failure_probability"]

for threshold in [0.50, 0.49, 0.28]:
    # A score at or above the threshold gives a prediction of 1.
    predictions = (scores >= threshold).astype(int)

    precision = precision_score(actual, predictions)
    recall = recall_score(actual, predictions)

    print("Threshold:", threshold)
    print("Precision:", f"{precision:.1%}")
    print("Recall:", f"{recall:.1%}")
    print()


precision_values, recall_values, thresholds = precision_recall_curve(actual, scores)

plt.step(recall_values, precision_values, where="post", marker="o")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision and recall for the five machines")
plt.grid(True)
plt.show()
