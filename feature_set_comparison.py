import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# 1. НАБОРИ ОЗНАК (МОДЕЛІ)
FEATURE_SETS = {
    "Модель 1": ["mean_delta_C_pF", "std_delta_C_pF", "slope_pF_per_s", "variation"],
    "Модель 2": ["mean_delta_C_pF", "std_delta_C_pF", "slope_pF_per_s"],
    "Модель 3": ["mean_delta_C_pF", "slope_pF_per_s"],
    "Модель 4": ["hf_energy_pF", "n_peaks"],
    "Модель 5": ["std_delta_C_pF", "slope_pF_per_s", "hf_energy_pF", "n_peaks"],
    "Модель 6": ["mean_delta_C_pF", "std_delta_C_pF", "slope_pF_per_s", "variation", "hf_energy_pF", "n_peaks"],
}

# Модель 5 без компенсації шуму: фіксований поріг піків і повна енергія ВЧ
UNCOMPENSATED = {
    "Модель 5 без компенсації": ["std_delta_C_pF", "slope_pF_per_s", "hf_energy_raw_pF", "n_peaks_raw"],
}

# 2. КЛАСИФІКАТОРИ (ті самі параметри, що в окремих скриптах)
class RBFNetwork(BaseEstimator, ClassifierMixin):
    """Як у rbf_network.py: центри k-середніх + логістична регресія."""

    def __init__(self, n_centers=16, sigma=1.0):
        self.n_centers = n_centers
        self.sigma = sigma

    def _transform(self, X):
        distances = np.linalg.norm(X[:, np.newaxis, :] - self.centers_[np.newaxis, :, :], axis=2)
        return np.exp(-(distances ** 2) / (2 * self.sigma ** 2))

    def fit(self, X, y):
        X = np.asarray(X)
        self.centers_ = KMeans(n_clusters=self.n_centers, random_state=42, n_init=10).fit(X).cluster_centers_
        self.output_ = LogisticRegression(max_iter=1000, random_state=42)
        self.output_.fit(self._transform(X), y)
        self.classes_ = self.output_.classes_
        return self

    def predict(self, X):
        return self.output_.predict(self._transform(np.asarray(X)))

CLASSIFIERS = {
    "kNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale")),
    "RBF-мережа": lambda: make_pipeline(StandardScaler(), RBFNetwork()),
    "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(8, 8), activation="relu", solver="adam", max_iter=500, random_state=42)),
}

# 3. НАВЧАННЯ ТА ОЦІНКА
train = pd.read_csv("rain_sensor_dataset/train.csv")
test = pd.read_csv("rain_sensor_dataset/test.csv")

SHIFTED = ["test_new_k", "test_new_tau", "test_new_noise", "test_new_sensor"]
shifted_tests = {name: pd.read_csv(f"rain_sensor_dataset/{name}.csv") for name in SHIFTED}

def evaluate(feature_sets):
    out = {}
    for model_name, columns in feature_sets.items():
        out[model_name] = {}
        for clf_name, factory in CLASSIFIERS.items():
            clf = factory().fit(train[columns], train["class_id"])
            prediction = clf.predict(test[columns])
            out[model_name][clf_name] = {
                "accuracy": float(accuracy_score(test["class_id"], prediction)),
                "macro_f1": float(f1_score(test["class_id"], prediction, average="macro")),
                "shifted": {
                    name: float(accuracy_score(data["class_id"], clf.predict(data[columns])))
                    for name, data in shifted_tests.items()
                },
                "shifted_cm": {
                    name: confusion_matrix(data["class_id"], clf.predict(data[columns])).tolist()
                    for name, data in shifted_tests.items()
                },
            }
            r = out[model_name][clf_name]
            print(f"{model_name} | {clf_name}: {r['accuracy']:.3f} | " + " ".join(f"{k[9:]}={v:.3f}" for k, v in r["shifted"].items()))
    return out

results = evaluate(FEATURE_SETS)
uncompensated = evaluate(UNCOMPENSATED)

# 4. ТЕПЛОКАРТА ТОЧНОСТІ
plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 12,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

model_names = list(FEATURE_SETS)
clf_names = list(CLASSIFIERS)
matrix = np.array([[results[m][c]["accuracy"] * 100 for c in clf_names] for m in model_names])

fig, ax = plt.subplots(figsize=(8.5, 4.6))
image = ax.imshow(matrix, cmap="Blues", vmin=70, vmax=100, aspect="auto")
for i in range(len(model_names)):
    for j in range(len(clf_names)):
        ax.text(j, i, f"{matrix[i, j]:.1f}".replace(".", ","), ha="center", va="center", fontsize=12,
                color="white" if matrix[i, j] > 89 else "#0b0b0b")
ax.set_xticks(range(len(clf_names)), clf_names)
ax.set_yticks(range(len(model_names)), model_names)
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Точність на тестовій вибірці, %")
fig.savefig(Path("figures") / "fig_feature_sets.png")
plt.close(fig)

# 4.1. ТОЧНІСТЬ
GEN_ROWS = [
    ("Модель 1", results["Модель 1"]),
    ("Модель 4", results["Модель 4"]),
    ("Модель 5 без\nкомпенсації шуму", uncompensated["Модель 5 без компенсації"]),
    ("Модель 5", results["Модель 5"]),
]
GEN_COLS = ["звичайний\nтест", "інша\nчутливість k", "інша\nстала τ", "шум ×2", "новий давач\n(усе разом)"]

gen = np.array([
    [row["MLP"]["accuracy"] * 100] + [row["MLP"]["shifted"][name] * 100 for name in SHIFTED]
    for _, row in GEN_ROWS
])

fig, ax = plt.subplots(figsize=(9, 4.0))
image = ax.imshow(gen, cmap="Blues", vmin=55, vmax=100, aspect="auto")
for i in range(gen.shape[0]):
    for j in range(gen.shape[1]):
        ax.text(j, i, f"{gen[i, j]:.1f}".replace(".", ","), ha="center", va="center", fontsize=12,
                color="white" if gen[i, j] > 85 else "#0b0b0b")
ax.set_xticks(range(len(GEN_COLS)), GEN_COLS)
ax.set_yticks(range(len(GEN_ROWS)), [name for name, _ in GEN_ROWS])
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Точність MLP, %")
fig.savefig(Path("figures") / "fig_generalization.png")
plt.close(fig)

# 5. СТАТИСТИКА V_C
variation_stats = {
    "median": float(train["variation"].median()),
    "p99": float(train["variation"].quantile(0.99)),
    "max": float(train["variation"].max()),
    "max_by_class": train.groupby("class_id")["variation"].max().round(1).tolist(),
}

with open(Path("figures") / "feature_sets.json", "w", encoding="utf-8") as f:
    json.dump({"feature_sets": FEATURE_SETS, "results": results, "uncompensated": uncompensated,
               "shifted_tests": SHIFTED, "variation": variation_stats}, f, ensure_ascii=False, indent=2)

print("\nvariation:", variation_stats)
