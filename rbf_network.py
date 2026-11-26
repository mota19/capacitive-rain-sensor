import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

train = pd.read_csv("rain_sensor_dataset/train.csv")
validation = pd.read_csv("rain_sensor_dataset/validation.csv")
test = pd.read_csv("rain_sensor_dataset/test.csv")

features = ["std_delta_C_pF", "slope_pF_per_s", "hf_energy_pF", "n_peaks"]

X_train = train[features].values
y_train = train["class_id"].values

X_validation = validation[features].values
y_validation = validation["class_id"].values

X_test = test[features].values
y_test = test["class_id"].values

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_validation = scaler.transform(X_validation)
X_test = scaler.transform(X_test)

n_centers = 16

kmeans = KMeans(n_clusters=n_centers, random_state=42, n_init=10)

kmeans.fit(X_train)

centers = kmeans.cluster_centers_

def rbf_transform(X, centers, sigma=1.0):
    distances = np.linalg.norm(X[:, np.newaxis, :] - centers[np.newaxis, :, :], axis=2)

    return np.exp(-(distances ** 2) / (2 * sigma ** 2))

X_train_rbf = rbf_transform(X_train, centers)

X_validation_rbf = rbf_transform(X_validation, centers)

X_test_rbf = rbf_transform(X_test, centers)

classifier = LogisticRegression(max_iter=1000, random_state=42)

classifier.fit(X_train_rbf, y_train)

validation_prediction = classifier.predict(X_validation_rbf)

print("Validation accuracy:")
print(accuracy_score(y_validation, validation_prediction))

test_prediction = classifier.predict(X_test_rbf)

print("\nTest accuracy:")
print(accuracy_score(y_test, test_prediction))

print("\nClassification report:")
print(classification_report(y_test, test_prediction, target_names=["dry", "light_rain", "moderate_rain", "heavy_rain"]))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, test_prediction))
