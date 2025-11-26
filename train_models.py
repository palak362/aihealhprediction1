# train_models.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
diabetes = pd.read_csv("C:\\Users\\palak priya\\Downloads\\archive (3)\\diabetes.csv")  
X = diabetes.drop(columns=["Outcome"])
y = diabetes["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
diabetes_model = RandomForestClassifier(n_estimators=100, random_state=42)
diabetes_model.fit(X_train, y_train)
print("Diabetes Accuracy:", accuracy_score(y_test, diabetes_model.predict(X_test)))
pickle.dump(diabetes_model, open("diabetes_model.pkl", "wb"))

heart = pd.read_csv("C:\\Users\\palak priya\\Downloads\\archive (4)\\heart.csv")   
X = heart.drop(columns=["target"])
y = heart["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
heart_model = RandomForestClassifier(n_estimators=100, random_state=42)
heart_model.fit(X_train, y_train)
print("Heart Accuracy:", accuracy_score(y_test, heart_model.predict(X_test)))
pickle.dump(heart_model, open("heart_model.pkl", "wb"))

stress = pd.read_csv("data/stress_detection_with_level.csv")   
if "stress_level" in stress.columns:
	X = stress.drop(columns=["stress_level"], errors='ignore')
	y = stress["stress_level"]
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
	stress_model = RandomForestClassifier(n_estimators=100, random_state=42)
	stress_model.fit(X_train, y_train)
	print("Stress Accuracy:", accuracy_score(y_test, stress_model.predict(X_test)))
	pickle.dump(stress_model, open("stress_model.pkl", "wb"))
else:
	print("Error: 'stress_level' column not found in stress_detection.csv. Please check the file.")
