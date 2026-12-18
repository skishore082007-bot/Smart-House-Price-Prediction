
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Load Dataset
df = pd.read_csv("Housing.csv")

# Clean Dataset
df.dropna(inplace=True)

# Features
X = df.drop("price", axis=1)

# Target
y = df["price"]

# Convert categorical data
X = pd.get_dummies(X, drop_first=True)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Test Model
y_pred = model.predict(X_test)

print("Model Training Completed!")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# Save Fresh Model
joblib.dump(model, "house_price_model.pkl")

print("New Model Saved Successfully!")