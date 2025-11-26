import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load dataset
df = pd.read_csv("train.csv")

# Handle missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Encode categorical columns
label_sex = LabelEncoder()
label_emb = LabelEncoder()

df["Sex"] = label_sex.fit_transform(df["Sex"])
df["Embarked"] = label_emb.fit_transform(df["Embarked"])

# Features & target
features = ["Pclass", "Sex", "Age", "Fare", "SibSp", "Parch", "Embarked"]
X = df[features]
y = df["Survived"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
log_model = LogisticRegression(max_iter=200)
tree_model = DecisionTreeClassifier()

log_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)

# Save model
joblib.dump((log_model, label_sex, label_emb), "model.pkl")

print("Model training complete! model.pkl created.")
