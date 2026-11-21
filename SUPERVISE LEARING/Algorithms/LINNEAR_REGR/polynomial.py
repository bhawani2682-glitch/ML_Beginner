import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Input data
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 5, 10, 17, 26])

# Convert input into polynomial features
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_poly, y)

# Prediction
prediction = model.predict(
    poly.transform([[6]])
)

print("Predicted value:", prediction[0])

# Visualization
plt.scatter(X, y)
plt.plot(X, model.predict(X_poly))
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Polynomial Regression")
plt.show()