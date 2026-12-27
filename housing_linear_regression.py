from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import numpy as np

data = fetch_california_housing()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)
print("model MAE:", mean_absolute_error(y_test, preds))

baseline = np.median(y_train)
print("baseline MAE:", mean_absolute_error(y_test, [baseline] * len(y_test)))