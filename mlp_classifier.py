import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Завантаження даних
train = pd.read_csv("rain_sensor_dataset/train.csv")
validation = pd.read_csv("rain_sensor_dataset/validation.csv")
test = pd.read_csv("rain_sensor_dataset/test.csv")

# 2. Вибираємо ознаки
features = ["std_delta_C_pF", "slope_pF_per_s", "hf_energy_pF", "n_peaks"]

X_train = train[features]
y_train = train["class_id"]

X_validation = validation[features]
y_validation = validation["class_id"]

X_test = test[features]
y_test = test["class_id"]

# 3. Нормалізація
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_validation = scaler.transform(X_validation)
X_test = scaler.transform(X_test)

# 4. Створення MLP
model = MLPClassifier(hidden_layer_sizes=(8, 8), activation="relu", solver="adam", max_iter=500, random_state=42)

# 5. Навчання
print("Навчання нейромережі...")

model.fit(X_train, y_train)

print("Навчання завершено!")

# 6. Validation
validation_prediction = model.predict(X_validation)

validation_accuracy = accuracy_score(y_validation, validation_prediction)

print("\nValidation accuracy:")
print(validation_accuracy)

# 7. Test
test_prediction = model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_prediction)

print("\nTest accuracy:")
print(test_accuracy)

# 8. Classification report
print("\nClassification report:")
print(classification_report(y_test, test_prediction, target_names=["dry", "light_rain", "moderate_rain", "heavy_rain"]))

# 9. Confusion matrix
cm = confusion_matrix(y_test, test_prediction)

print("\nConfusion matrix:")
print(cm)
