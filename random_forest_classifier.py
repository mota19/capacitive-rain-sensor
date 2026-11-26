import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Завантаження готового dataset
train = pd.read_csv("rain_sensor_dataset/train.csv")
validation = pd.read_csv("rain_sensor_dataset/validation.csv")
test = pd.read_csv("rain_sensor_dataset/test.csv")

# 2. Ознаки
feature_names = ["std_delta_C_pF", "slope_pF_per_s", "hf_energy_pF", "n_peaks"]

X_train = train[feature_names]
y_train = train["class_id"]

X_validation = validation[feature_names]
y_validation = validation["class_id"]

X_test = test[feature_names]
y_test = test["class_id"]

# 3. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# 4. Навчання
rf.fit(X_train, y_train)

# 5. Прогноз
validation_pred = rf.predict(X_validation)
test_pred = rf.predict(X_test)

# 6. Validation accuracy
validation_accuracy = accuracy_score(y_validation, validation_pred)

print("Validation accuracy:")
print(validation_accuracy)

# 7. Test accuracy
test_accuracy = accuracy_score(y_test, test_pred)

print("\nTest accuracy:")
print(test_accuracy)

# 8. Classification report
print("\nClassification report:")
print(classification_report(y_test, test_pred, target_names=["dry", "light_rain", "moderate_rain", "heavy_rain"]))

# 9. Confusion matrix
print("\nConfusion matrix:")
print(confusion_matrix(y_test, test_pred))

# 10. Важливість ознак
print("\nFeature importance:")

for feature, importance in zip(feature_names, rf.feature_importances_):
    print(f"{feature}: {importance:.4f}")
