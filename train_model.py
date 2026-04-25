import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

folder = "dataset"

X = []
y = []

for file in os.listdir(folder):
    if file.endswith(".csv"):

        label = file.replace(".csv", "")

        data = pd.read_csv(f"{folder}/{file}", header=None)

        for _, row in data.iterrows():
            X.append(row.tolist())
            y.append(label)

df_X = pd.DataFrame(X)

X_train, X_test, y_train, y_test = train_test_split(
    df_X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

print("Accuracy:", round(acc * 100, 2), "%")

joblib.dump(model, "model.pkl")

print("Model saved as model.pkl")