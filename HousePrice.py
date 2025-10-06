
# Case Study: House Price Prediction using Linear, Ridge, and Polynomial Regression

# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Step 2: Generate Synthetic Dataset (House size vs Price)
np.random.seed(42)
house_size = 2.5 * np.random.randn(1000) + 25    # house size in 1000 sq ft
house_price = 50000 + (house_size * 15000) + (np.random.randn(1000) * 10000)

df = pd.DataFrame({"HouseSize": house_size, "Price": house_price})

# Step 3: Split Data
X = df[['HouseSize']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred_lin = lin_reg.predict(X_test)

print("Linear Regression:")
print("MSE:", mean_squared_error(y_test, y_pred_lin))
print("R2 Score:", r2_score(y_test, y_pred_lin))

# Step 5: Ridge Regression
ridge_reg = Ridge(alpha=1.0)
ridge_reg.fit(X_train, y_train)
y_pred_ridge = ridge_reg.predict(X_test)

print("\nRidge Regression:")
print("MSE:", mean_squared_error(y_test, y_pred_ridge))
print("R2 Score:", r2_score(y_test, y_pred_ridge))

# Step 6: Polynomial Regression (degree = 2)
poly = PolynomialFeatures(degree=2)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

poly_reg = LinearRegression()
poly_reg.fit(X_poly_train, y_train)
y_pred_poly = poly_reg.predict(X_poly_test)

print("\nPolynomial Regression (degree=2):")
print("MSE:", mean_squared_error(y_test, y_pred_poly))
print("R2 Score:", r2_score(y_test, y_pred_poly))

# Step 7: Visualization
plt.scatter(X, y, color='blue', alpha=0.5, label="Data")

# Linear
plt.plot(X_test, y_pred_lin, color='red', label="Linear Regression")

# Ridge
plt.plot(X_test, y_pred_ridge, color='green', label="Ridge Regression")

# Polynomial (sorted for smooth curve)
X_test_sorted = np.sort(X_test, axis=0)
plt.plot(
    X_test_sorted,
    poly_reg.predict(poly.transform(X_test_sorted)),
    color='orange', label="Polynomial Regression (deg=2)"
)

plt.xlabel("House Size (1000 sq ft)")
plt.ylabel("Price ($)")
plt.legend()
plt.show()
