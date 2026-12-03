from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

csv_path = Path(__file__).parent / "machine_predictions.csv"
df = pd.read_csv(csv_path)

false_positive_rate, true_positive_rate, thresholds = roc_curve(
    df["actual_failure"],
    df["failure_probability"],
    drop_intermediate=False,
)

results = pd.DataFrame(
    {
        "threshold": thresholds,
        "false_positive_rate": false_positive_rate,
        "true_positive_rate": true_positive_rate,
    }
)

print(results.to_string(index=False))

plt.plot(false_positive_rate, true_positive_rate, marker="o")
plt.xlabel("False positive rate (healthy machines flagged)")
plt.ylabel("True positive rate (failures caught)")
plt.title("ROC curve for the five machines")
plt.grid(True)

auc = roc_auc_score(df["actual_failure"], df["failure_probability"])
print("ROC-AUC: ", auc)
plt.show()
