import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

train = pd.read_csv("rain_sensor_dataset/train.csv")
validation = pd.read_csv("rain_sensor_dataset/validation.csv")
test = pd.read_csv("rain_sensor_dataset/test.csv")

features = ["std_delta_C_pF", "slope_pF_per_s", "hf_energy_pF", "n_peaks"]

X_train = train[features]
y_train = train["class_id"]

X_validation = validation[features]
y_validation = validation["class_id"]

X_test = test[features]
y_test = test["class_id"]

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_validation = scaler.transform(X_validation)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

validation_prediction = knn.predict(X_validation)

validation_accuracy = accuracy_score(y_validation, validation_prediction)

print("Validation accuracy:")
print(validation_accuracy)

test_prediction = knn.predict(X_test)

test_accuracy = accuracy_score(y_test, test_prediction)

print("\nTest accuracy:")
print(test_accuracy)
print("\nClassification report:")
print(classification_report(y_test, test_prediction, target_names=["dry", "light_rain", "moderate_rain", "heavy_rain"]))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, test_prediction))
