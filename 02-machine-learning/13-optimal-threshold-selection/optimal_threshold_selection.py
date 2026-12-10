"""
LESSON 13 - OPTIMAL THRESHOLD SELECTION

OBJECTIVE
Find the best decision threshold according to the business objective.

A classification model produces probability scores.
The threshold converts these probabilities into predictions (0 or 1).

Example:
Probability = 0.49

Threshold = 0.50 -> Prediction = 0
Threshold = 0.40 -> Prediction = 1

Changing the threshold does not retrain the model.


BUSINESS EXAMPLE

Imagine three companies using the same model.

Company A - Expensive inspections
    Objective: Minimize false alarms while detecting as many
    failures as possible at maximum precision.
    Selected threshold: 0.72
    Precision: 100%
    Recall: 66.7%

Company B - Critical machine failures
    Objective: Detect every failure with as few false alarms
    as possible.
    Selected threshold: 0.49
    Precision: 75%
    Recall: 100%

Company C - Balanced performance
    Objective: Balance precision and recall.
    Selected threshold: 0.49
    F1-score: 85.7%


IMPORTANT NOTES

- There is no universal best threshold.
- The best threshold depends on the business objective.
- Lowering the threshold increases or maintains recall.
- Precision can increase or decrease when changing the threshold.
- Changing the threshold affects the confusion matrix,
  accuracy, precision, recall and F1-score.
- ROC-AUC and Log Loss remain unchanged because they use
  the original probability scores.

DATA SPLITTING

Training data   -> Train the model.
Validation data -> Select the best threshold.
Testing data    -> Evaluate the final model.

Never select the best threshold using the test dataset.
This can produce an overly optimistic evaluation.
"""

import pandas as pd
from pathlib import Path

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

csv_path = Path(__file__).parent / "machine_predictions.csv"

df = pd.read_csv(csv_path)

actual = df["actual_failure"]
scores = df["failure_probability"]

thresholds = sorted(scores.unique(), reverse=True)

print("Thresholds:", thresholds)

# Store the evaluation results for each threshold.
results = []

# A lower threshold generally produces more positive predictions.
# Recall can increase, while precision may increase or decrease.

for threshold in thresholds:

    # Convert probabilities into binary predictions.
    # Probability >= threshold → 1
    # Probability < threshold  → 0
    predictions = (scores >= threshold).astype(int)

    # Precision: How many predicted failures were real?
    precision = precision_score(actual, predictions, zero_division=0)

    # Recall: How many actual failures did we detect?
    recall = recall_score(actual, predictions, zero_division=0)

    # F1: Balance between precision and recall.
    f1 = f1_score(actual, predictions, zero_division=0)

    # Save the metrics for the current threshold.
    results.append(
        {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1}
    )

# Convert the list of dictionaries into a DataFrame.
results_df = pd.DataFrame(results)

# Round only for display.
# Keep the original values for accurate threshold selection.
print(results_df.round(3))


"""
THRESHOLD SELECTION USING F1-SCORE

Business example:
A company wants to detect machine failures while avoiding
too many unnecessary inspections.

The company gives equal importance to precision and recall.

F1-score is useful when we want to balance both metrics.

Important:
A high F1-score does not guarantee the lowest business cost.
"""

best_index = int(results_df["f1"].argmax())
best_result = results_df.iloc[best_index]

print("Best index:", best_index)
print("Best result:")
print(best_result)

# Extract the optimal threshold.
best_threshold = best_result["threshold"]

print("Best threshold:", best_threshold)


"""
RESULTS INTERPRETATION

Best threshold = 0.49
Precision      = 75%
Recall         = 100%
F1-score       = 85.71%

The model detects all three actual failures.
It generates four alerts, including one false alarm.

Among the tested thresholds, 0.49 provides the highest
F1-score on our validation dataset.

This threshold should be evaluated on unseen test data
before using it in production.
"""
# ==========================================
# COMPANY A - MAXIMIZE PRECISION
# ==========================================

"""
Business example:
Each machine inspection costs $5,000.

The company wants to avoid unnecessary inspections.

Objective:
1. Select the highest precision.
2. If multiple thresholds have the same precision,
   select the one with the highest recall.

This allows us to detect more failures while
maintaining maximum precision.
"""

company_a = results_df.sort_values(by=["precision", "recall"], ascending=False).iloc[0]

print("\nCompany A - Maximum Precision")
print(company_a)


# ==========================================
# COMPANY B - MAXIMIZE RECALL
# ==========================================

"""
Business example:
A missed machine failure could cost $100,000.

The company wants to detect every possible failure.
It accepts some unnecessary inspections.

Objective:
1. Select the highest recall.
2. If multiple thresholds have the same recall,
   select the one with the highest precision.
"""

company_b = results_df.sort_values(by=["recall", "precision"], ascending=False).iloc[0]

print("\nCompany B - Maximum Recall")
print(company_b)


# ==========================================
# COMPANY C - MAXIMIZE F1-SCORE
# ==========================================

"""
Business example:
The company wants to balance failure detection
and unnecessary inspections.

Both precision and recall are important.

Objective:
Select the threshold with the highest F1-score.
"""

company_c = results_df.sort_values(by="f1", ascending=False).iloc[0]

print("\nCompany C - Maximum F1-score")
print(company_c)


# ==========================================
# FINAL COMPARISON
# ==========================================

comparison = pd.DataFrame(
    [company_a, company_b, company_c], index=["Company A", "Company B", "Company C"]
)

print("\nFinal Comparison")
print(comparison.round(3))


"""
FINAL RESULTS AND IMPORTANT NOTES

Company A:
Threshold = 0.72
Precision = 100%
Recall = 66.67%
No false alarms, but one missed failure.

Company B:
Threshold = 0.49
Precision = 75%
Recall = 100%
All failures detected, with one false alarm.

Company C:
Threshold = 0.49
F1-score = 85.71%
Best balance between precision and recall.

IMPORTANT LESSONS:

- There is no universal best threshold.
- Different business objectives can produce
  different optimal thresholds.
- Different objectives can also produce the same
  threshold, as with Company B and Company C.
- Changing the threshold does not retrain the model.
- The predicted probabilities remain unchanged.
- Threshold selection must use validation data.
- The final evaluation must use unseen test data.
- Maximizing F1 does not guarantee minimum business cost.
"""
