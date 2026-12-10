"""
LESSON 14 - RIDGE REGRESSION (L2 REGULARIZATION)

OBJECTIVE
Predict house prices and compare Linear Regression
with Ridge Regression.

BUSINESS EXAMPLE
A real estate company wants to estimate house prices
using surface, bedrooms, bathrooms, age and location.

Some features are strongly correlated.
For example, larger houses generally have more bedrooms
and bathrooms.

This can make Linear Regression coefficients unstable.


LINEAR REGRESSION

Minimizes the sum of squared prediction errors.

Loss = Sum of Squared Errors


RIDGE REGRESSION

Adds a penalty to discourage large weights.

Loss = Sum of Squared Errors + alpha * Sum of Squared Weights

The intercept is normally excluded from the penalty.


ALPHA - REGULARIZATION STRENGTH

Small alpha  -> Weak regularization.
Large alpha  -> Strong regularization.

Too much regularization can cause underfitting.

Remember:
Logistic Regression -> Smaller C means stronger regularization.
Ridge Regression    -> Larger alpha means stronger regularization.


IMPORTANT NOTES

- Ridge Regression can help reduce overfitting.
- Ridge is useful when features are strongly correlated.
- Ridge generally shrinks weights without making them exactly zero.
- Feature scaling is important before applying Ridge.
- The best alpha should be selected using cross-validation.
- Ridge does not always outperform Linear Regression.
"""

import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# ==========================================
# STEP 1 - LOAD THE DATASET
# ==========================================

csv_path = Path(__file__).parent / "house_prices.csv"

df = pd.read_csv(csv_path)

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical information:")
print(df.describe())


# ==========================================
# STEP 2 - FEATURE CORRELATION
# ==========================================

"""
CORRELATION

Measures the strength and direction of a linear
relationship between two variables.

+1 = Perfect positive linear relationship.
 0 = No linear correlation.
-1 = Perfect negative linear relationship.

MULTICOLLINEARITY

Occurs when input features are strongly linearly related.

Example:
Surface increases -> Bedrooms generally increase.

This can make individual Linear Regression
weights unstable.

Ridge can help stabilize these weights.
"""

correlation = df.corr()

print("\nCorrelation matrix:")
print(correlation.round(2))


# ==========================================
# STEP 3 - FEATURES AND TARGET
# ==========================================

# X contains the information used to predict house prices.
# y contains the actual house prices.

X = df.drop(columns=["price"])
y = df["price"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())


# ==========================================
# STEP 4 - TRAIN AND TEST SPLIT
# ==========================================

"""
Training data:
Used to learn weights and bias.

Testing data:
Used to evaluate performance on unseen houses.

Both Linear Regression and Ridge must use the same
training and testing datasets for a fair comparison.

random_state=42 makes the split reproducible.
"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
# ==========================================
# STEP 4 - TRAIN AND TEST SPLIT
# ==========================================

"""
Training data:
Used to learn weights and bias.

Testing data:
Used to evaluate performance on unseen houses.

Both Linear Regression and Ridge must use the same
training and testing datasets for a fair comparison.

random_state=42 makes the split reproducible.
"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==========================================
# STEP 5 - FEATURE SCALING
# ==========================================

"""
WHY STANDARD SCALER?

Ridge penalizes large weights.

Features with different measurement scales can
receive unequal penalties because of their units.

StandardScaler transforms each feature using:

Scaled value = (value - mean) / standard deviation

After scaling, nonconstant training features have:
Mean = 0
Standard deviation = 1

IMPORTANT - AVOID DATA LEAKAGE

fit_transform() -> Learn statistics from training data.
transform()     -> Apply training statistics to test data.

Never fit the scaler on the test dataset.
"""

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nBefore scaling:")
print(X_train.head())

print("\nAfter scaling:")
print(X_train_scaled[:5])

# ==========================================
# STEP 5 - FEATURE SCALING
# ==========================================

"""
WHY STANDARD SCALER?

Ridge penalizes large weights.

Features with different measurement scales can
receive unequal penalties because of their units.

StandardScaler transforms each feature using:

Scaled value = (value - mean) / standard deviation

After scaling, nonconstant training features have:
Mean = 0
Standard deviation = 1

IMPORTANT - AVOID DATA LEAKAGE

fit_transform() -> Learn statistics from training data.
transform()     -> Apply training statistics to test data.

Never fit the scaler on the test dataset.
"""

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nBefore scaling:")
print(X_train.head())

print("\nAfter scaling:")
print(X_train_scaled[:5])

# Verify that scaling worked correctly.

print("\nMean after scaling:")
print(X_train_scaled.mean(axis=0).round(3))

print("\nStandard deviation after scaling:")
print(X_train_scaled.std(axis=0).round(3))

# STEP 6 - Train Linear Regression
# fit() learns one weight per feature and one intercept from the training houses.
linear_model = LinearRegression()
linear_model.fit(X_train_scaled, y_train)

# STEP 7 - Train Ridge on the same houses
# Larger houses often have more bedrooms and bathrooms.
# These features carry some of the same information about price.
# Ridge penalizes large squared weights when fitting the prices.
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_scaled, y_train)

# STEP 8 - Compare the five weights side by side
# coef_ stores the weights in the same order as the input columns.
weights = pd.DataFrame(
    {
        "feature": X_train.columns,
        "linear_weight": linear_model.coef_,
        "ridge_weight": ridge_model.coef_,
    }
)

print("\nWeights in dollars:")
print(weights.round(2).to_string(index=False))

# A scaled value of zero means that feature is at its training average.
# The intercept is the predicted price when all five features are at their averages.
print("\nLinear intercept:", linear_model.intercept_)
print("Ridge intercept:", ridge_model.intercept_)
print("Average training price:", y_train.mean())

# STEP 6 - Train Linear Regression
# fit() learns one weight per feature and one intercept from the training houses.
linear_model = LinearRegression()
linear_model.fit(X_train_scaled, y_train)

# STEP 7 - Train Ridge on the same houses
# Larger houses often have more bedrooms and bathrooms.
# These features carry some of the same information about price.
# Ridge penalizes large squared weights when fitting the prices.
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_scaled, y_train)

# STEP 8 - Compare the five weights side by side
# coef_ stores the weights in the same order as the input columns.
weights = pd.DataFrame(
    {
        "feature": X_train.columns,
        "linear_weight": linear_model.coef_,
        "ridge_weight": ridge_model.coef_,
    }
)

print("\nWeights in dollars:")
print(weights.round(2).to_string(index=False))

# A scaled value of zero means that feature is at its training average.
# The intercept is the predicted price when all five features are at their averages.
print("\nLinear intercept:", linear_model.intercept_)
print("Ridge intercept:", ridge_model.intercept_)
print("Average training price:", y_train.mean())

# STEP 9 - Predict prices for the six test houses
# Use the same scaled test houses for both models so the comparison is fair.
linear_predictions = linear_model.predict(X_test_scaled)
ridge_predictions = ridge_model.predict(X_test_scaled)

# Residual = actual price - predicted price.
# Positive means we estimated too low. Negative means we estimated too high.
comparison = pd.DataFrame(
    {
        "actual_price": y_test,
        "linear_price": linear_predictions,
        "ridge_price": ridge_predictions,
        "linear_residual": y_test - linear_predictions,
        "ridge_residual": y_test - ridge_predictions,
    }
)

print("\nPrices and mistakes for each test house ($):")
print(comparison.round(0).to_string(index=False))

# MAE answers the buyer's question in dollars.
# RMSE gives larger mistakes more influence.
# R² compares the predictions with using the average price of the test houses.
for name, predictions in [
    ("Linear Regression", linear_predictions),
    ("Ridge Regression", ridge_predictions),
]:
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\n", name)
    print(f"MAE:  ${mae:,.0f}")
    print(f"RMSE: ${rmse:,.0f}")
    print(f"R²:   {r2:.3f}")
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

# STEP 10 - Choose alpha using only the 24 training houses.
# Start with unscaled X_train. The pipeline fits a fresh scaler on the
# 18 training houses in each fold. This keeps validation data out of scaling.
pipeline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])

# "ridge__alpha" means the alpha setting of the step named "ridge".
alpha_values = [0.01, 0.1, 1, 10, 100]
folds = KFold(n_splits=4, shuffle=True, random_state=42)

search = GridSearchCV(
    estimator=pipeline,
    param_grid={"ridge__alpha": alpha_values},
    scoring="neg_mean_absolute_error",
    cv=folds,
)

search.fit(X_train, y_train)

# Scikit-learn uses negative MAE because its search picks the highest score.
# Change the sign back to display the average mistake in dollars.
results = pd.DataFrame(
    {
        "alpha": search.cv_results_["param_ridge__alpha"],
        "validation_mae_dollars": -search.cv_results_["mean_test_score"],
    }
)

print("\nAverage validation error for each alpha:")
print(results.round(2).to_string(index=False))

print("\nBest alpha:", search.best_params_["ridge__alpha"])
print(f"Best validation MAE: ${-search.best_score_:,.2f}")


# The best pipeline already contains the scaler and the trained Ridge model.
# Give it the original X_test because the pipeline scales each house itself.
best_ridge = search.best_estimator_
tuned_predictions = best_ridge.predict(X_test)

# Compare all three models on exactly the same six houses.
# MAE is our main metric because the company wants the average mistake in dollars.
test_predictions = {
    "Linear Regression": linear_predictions,
    "Ridge (alpha=1)": ridge_predictions,
    "Tuned Ridge": tuned_predictions,
}

print("\nSelected alpha:", search.best_params_["ridge__alpha"])
print("\nAverage pricing mistake on the six test houses:")

for name, predictions in test_predictions.items():
    mae = mean_absolute_error(y_test, predictions)
    print(f"{name}: ${mae:,.2f}")
