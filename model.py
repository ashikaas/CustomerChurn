# model.py - For training and saving the churn prediction model
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Step 1: Load dataset
data = pd.read_csv("data.csv")

# Drop customerID as it's not needed
data.drop("customerID", axis=1, inplace=True)

# Convert 'TotalCharges' to numeric, handle errors
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors='coerce')
data.dropna(inplace=True)

# Convert categorical columns to dummy variables
data = pd.get_dummies(data, drop_first=True)

# Separate features and target
X = data.drop("Churn_Yes", axis=1)
y = data["Churn_Yes"]

# Step 2: Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 4: Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy:.2f}")

# Step 5: Save model
joblib.dump(model, "churn_model.pkl")
print("Model saved as churn_model.pkl")
