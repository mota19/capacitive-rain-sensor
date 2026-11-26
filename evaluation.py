import contextlib
import io
import json
import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

# 1. СТИЛЬ
CLASS_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
ACCENT = "#1c5cab"
ACCENT_2 = "#eb6834"

CLASS_NAMES_UA = ["Сухо", "Слабкий дощ", "Помірний дощ", "Сильний дощ"]
SHORT_NAMES = ["Сухо", "Слаб.", "Пом.", "Сильн."]

TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

metrics = {}

def save(fig, name):
    fig.savefig(output_dir / name)
    plt.close(fig)

# 2. ГЕНЕРАТОР СИГНАЛІВ ІЗ data_generation.py
source = Path("data_generation.py").read_text(encoding="utf-8")
sim = {}
exec(source.split("# 5. ГЕНЕРАЦІЯ DATASET")[0], sim)

T = sim["T"]
FS = sim["FS"]

# 3. СКЛАДОВІ СИГНАЛУ
EXAMPLE_SEEDS = {"components": 7, "signals": 7, "hf_peaks": 11}
sim["rng"] = np.random.default_rng(EXAMPLE_SEEDS["components"])
signal, parts = sim["generate_signal"](2, return_components=True)

fig, axes = plt.subplots(5, 1, figsize=(10, 9.5), sharex=True)

panels = [
    (parts["water"], r"$C_0 + \Delta C_0 + k \cdot h(t)$", "а) повільна складова (накопичення води)"),
    (parts["drops"], r"$D(t)$", "б) імпульси окремих крапель"),
    (parts["drift"], r"$n_T(t)$", "в) температурний дрейф"),
    (parts["noise"], r"$n_{EM}(t)$", "г) електромагнітні завади (шум та імпульсні сплески)"),
    (signal, r"$C_{meas}(t)$", "д) результуючий сигнал після квантування АЦП"),
]

for ax, (values, ylabel, title) in zip(axes, panels):
    ax.plot(T, values, color=ACCENT, linewidth=1.4)
    ax.axvline(parts["rain_start"], color=ACCENT_2, linewidth=1, linestyle="--")
    ax.set_ylabel(ylabel + ", пФ")
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)

axes[0].text(parts["rain_start"] + 0.1, axes[0].get_ylim()[1], r"$t_0$ – початок дощу", color=ACCENT_2, va="top", fontsize=11)
axes[-1].set_xlabel("t, с")
fig.tight_layout()
save(fig, "fig_components.png")

# 4. ПРИКЛАДИ СИГНАЛІВ ЧОТИРЬОХ КЛАСІВ
sim["rng"] = np.random.default_rng(EXAMPLE_SEEDS["signals"])
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)

for class_id, ax in enumerate(axes.flat):
    ax.plot(T, sim["generate_signal"](class_id), color=CLASS_COLORS[class_id], linewidth=1.5)
    ax.set_title(CLASS_NAMES_UA[class_id], color=TEXT, fontsize=13)
    ax.set_ylabel("C, пФ")

for ax in axes[1]:
    ax.set_xlabel("t, с")

fig.tight_layout()
save(fig, "fig_signals.png")

# 5. ВИДІЛЕННЯ ВЧ-СКЛАДОВОЇ ТА ПІКІВ
sim["rng"] = np.random.default_rng(EXAMPLE_SEEDS["hf_peaks"])
C = sim["generate_signal"](1)
smooth = sim["uniform_filter1d"](C, sim["SMOOTH_WINDOW"])
hf = C - smooth
baseline_n = int(sim["BASELINE_TIME"] * FS)
noise_floor = np.sqrt(np.mean(hf[:baseline_n] ** 2))
threshold = max(sim["PEAK_HEIGHT"], sim["PEAK_NOISE_FACTOR"] * noise_floor)
peaks, _ = sim["find_peaks"](hf, height=threshold, distance=2)

fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

axes[0].plot(T, C, color=CLASS_COLORS[1], linewidth=1.3, label="C[n] – вихідний сигнал")
axes[0].plot(T, smooth, color=ACCENT_2, linewidth=2, label=r"$C_{sm}[n]$ – ковзне середнє (L = 9)")
axes[0].axhline(C[:baseline_n].mean(), color=TEXT_SECONDARY, linewidth=1, linestyle=":", label=r"$C_b$ – базова лінія")
axes[0].axvspan(0, sim["BASELINE_TIME"], color=GRID, alpha=0.6)
axes[0].set_ylabel("C, пФ")
axes[0].set_title("а) вихідний і згладжений сигнали", loc="left", fontsize=12, color=TEXT)
axes[0].legend(loc="upper left", fontsize=10.5)

axes[1].plot(T, hf, color=ACCENT, linewidth=1.3, label=r"$C[n] - C_{sm}[n]$")
axes[1].axhline(threshold, color=ACCENT_2, linewidth=1, linestyle="--",
                label=f"поріг max(0,5; 4σ_b) = {threshold:.2f} пФ".replace(".", ",").replace("σ_b", r"$\sigma_b$"))
axes[1].axvspan(0, sim["BASELINE_TIME"], color=GRID, alpha=0.6)
axes[1].scatter(T[peaks], hf[peaks], s=60, color=ACCENT_2, zorder=3, edgecolor="white", linewidth=1.2, label=f"виявлені піки ({len(peaks)})")
axes[1].set_ylabel("ВЧ-складова, пФ")
axes[1].set_xlabel("t, с")
axes[1].set_title("б) високочастотна складова та виявлені краплі", loc="left", fontsize=12, color=TEXT)
axes[1].legend(loc="upper left", fontsize=10.5)

fig.tight_layout()
save(fig, "fig_hf_peaks.png")

metrics["hf_example"] = {
    "n_peaks": int(len(peaks)),
    "hf_rms": float(np.sqrt(max(np.mean(hf ** 2) - noise_floor ** 2, 0.0))),
    "noise_floor": float(noise_floor),
    "threshold": float(threshold),
}

# 6. РОЗПОДІЛ ОЗНАК ЗА КЛАСАМИ
train = pd.read_csv("rain_sensor_dataset/train.csv")
validation = pd.read_csv("rain_sensor_dataset/validation.csv")
test = pd.read_csv("rain_sensor_dataset/test.csv")

FEATURES = ["std_delta_C_pF", "slope_pF_per_s", "hf_energy_pF", "n_peaks"]
FEATURE_LABELS = {
    "std_delta_C_pF": r"$\sigma_C$, пФ",
    "slope_pF_per_s": r"$dC/dt$, пФ/с",
    "hf_energy_pF": r"$E_C$, пФ",
    "n_peaks": "Кількість піків",
}
FEATURE_SHORT = {
    "std_delta_C_pF": r"$\sigma_C$",
    "slope_pF_per_s": r"$dC/dt$",
    "hf_energy_pF": r"$E_C$",
    "n_peaks": "peaks",
}

fig, axes = plt.subplots(2, 2, figsize=(10, 7))

for ax, column in zip(axes.flat, FEATURES):
    data = [train.loc[train["class_id"] == c, column] for c in range(4)]
    box = ax.boxplot(
        data, patch_artist=True, widths=0.6, showfliers=False,
        medianprops={"color": "white", "linewidth": 2},
        whiskerprops={"color": TEXT_SECONDARY},
        capprops={"color": TEXT_SECONDARY},
    )
    for patch, color in zip(box["boxes"], CLASS_COLORS):
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
    ax.set_xticks(range(1, 5), CLASS_NAMES_UA, fontsize=10)
    ax.set_ylabel(FEATURE_LABELS[column])
    ax.grid(axis="x", visible=False)
    if column == "n_peaks":
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

fig.tight_layout()
save(fig, "fig_features.png")

grouped = train.groupby("class_id")
metrics["feature_stats"] = {
    column: {
        "mean": grouped[column].mean().round(3).tolist(),
        "q1": grouped[column].quantile(0.25).round(3).tolist(),
        "median": grouped[column].median().round(3).tolist(),
        "q3": grouped[column].quantile(0.75).round(3).tolist(),
    }
    for column in FEATURES
}

# 7. КОРЕЛЯЦІЯ ОЗНАК
corr = train[FEATURES].corr().values

fig, ax = plt.subplots(figsize=(5.6, 4.8))
image = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=12,
                color="white" if corr[i, j] > 0.6 else TEXT)
labels = [FEATURE_SHORT[f] for f in FEATURES]
ax.set_xticks(range(4), labels)
ax.set_yticks(range(4), labels)
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Коефіцієнт кореляції Пірсона")
save(fig, "fig_corr.png")

metrics["corr"] = np.round(corr, 3).tolist()

# 8. МОДЕЛІ - ЗАПУСК СКРИПТІВ
models = {
    "kNN": ("knn_classifier.py", "knn", "test_prediction"),
    "SVM": ("svm_classifier.py", "svm", "test_prediction"),
    "RBF-мережа": ("rbf_network.py", "classifier", "test_prediction"),
    "MLP": ("mlp_classifier.py", "model", "test_prediction"),
}

def count_parameters(name, ns):
    if name == "kNN":
        return int(ns["X_train"].size + len(ns["y_train"]))
    if name == "SVM":
        m = ns["svm"]
        return int(m.support_vectors_.size + m.dual_coef_.size + m.intercept_.size)
    if name == "RBF-мережа":
        m = ns["classifier"]
        return int(ns["centers"].size + m.coef_.size + m.intercept_.size)
    m = ns["model"]
    return int(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_))

def single_predict_ms(model, X):
    sample = X[:1] if not hasattr(X, "iloc") else X.iloc[:1]
    for _ in range(5):
        model.predict(sample)
    runs = 200
    start = time.perf_counter()
    for _ in range(runs):
        model.predict(sample)
    return (time.perf_counter() - start) / runs * 1e3

results = {}

for name, (script, model_name, prediction_name) in models.items():
    with contextlib.redirect_stdout(io.StringIO()):
        ns = runpy.run_path(script)
    model = ns[model_name]
    y_true = np.asarray(ns["y_test"])
    y_pred = ns[prediction_name]
    X_val = ns["X_validation_rbf"] if name == "RBF-мережа" else ns["X_validation"]
    X_tst = ns["X_test_rbf"] if name == "RBF-мережа" else ns["X_test"]
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred)
    results[name] = {
        "val_accuracy": float(accuracy_score(ns["y_validation"], model.predict(X_val))),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "precision": precision.round(4).tolist(),
        "recall": recall.round(4).tolist(),
        "f1": f1.round(4).tolist(),
        "cm": confusion_matrix(y_true, y_pred).tolist(),
        "n_params": count_parameters(name, ns),
        "predict_ms": round(single_predict_ms(model, X_tst), 3),
    }
    if name == "MLP":
        importance = permutation_importance(model, X_tst, y_true, n_repeats=20, random_state=42)
        metrics["importance"] = dict(zip(FEATURES, np.round(importance.importances_mean, 4).tolist()))
        metrics["importance_std"] = dict(zip(FEATURES, np.round(importance.importances_std, 4).tolist()))
    if name == "SVM":
        metrics["svm_support_vectors"] = int(model.n_support_.sum())
    print(f"{name}: {results[name]['accuracy']:.4f}")

metrics["models"] = results

signals = [sim["generate_signal"](c % 4) for c in range(1000)]
start = time.perf_counter()
for s in signals:
    sim["extract_features"](s)
metrics["feature_extraction_ms"] = round((time.perf_counter() - start) / len(signals) * 1e3, 3)

metrics["dataset"] = {"train": len(train), "validation": len(validation), "test": len(test)}

# 9. ПОРІВНЯННЯ ТОЧНОСТІ
order = sorted(results, key=lambda n: results[n]["accuracy"])
accuracies = [results[n]["accuracy"] * 100 for n in order]

x_min = np.floor(min(accuracies)) - 1

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hlines(range(len(order)), x_min, accuracies, color=GRID, linewidth=2)
ax.scatter(accuracies, range(len(order)), s=90, color=ACCENT, zorder=3)
for y, value in enumerate(accuracies):
    ax.text(value + 0.12, y, f"{value:.1f} %".replace(".", ","), va="center", color=TEXT)
ax.set_yticks(range(len(order)), order)
ax.set_xlim(x_min, 100)
ax.set_xlabel("Точність на тестовій вибірці, %")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig_accuracy.png")

# 10. F1 ЗА КЛАСАМИ
names = list(models)
f1_matrix = np.array([results[n]["f1"] for n in names])

fig, ax = plt.subplots(figsize=(7.5, 4.2))
image = ax.imshow(f1_matrix, cmap="Blues", vmin=0.9, vmax=1.0, aspect="auto")
for i in range(len(names)):
    for j in range(4):
        ax.text(j, i, f"{f1_matrix[i, j]:.3f}".replace(".", ","), ha="center", va="center", fontsize=12,
                color="white" if f1_matrix[i, j] > 0.955 else TEXT)
ax.set_xticks(range(4), CLASS_NAMES_UA)
ax.set_yticks(range(len(names)), names)
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="F1-міра")
save(fig, "fig_f1_classes.png")

# 11. МАТРИЦІ ПОМИЛОК
fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.4))
axes = axes.flat

for ax, name in zip(axes, names):
    cm = np.array(results[name]["cm"])
    share = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11, color="white" if share[i, j] > 0.5 else TEXT)
    ax.set_title(f"{name} ({results[name]['accuracy'] * 100:.1f} %)".replace(".", ","), color=TEXT, fontsize=12)
    ax.set_xticks(range(4), SHORT_NAMES, fontsize=10)
    ax.set_yticks(range(4), SHORT_NAMES, fontsize=10)
    ax.set_xlabel("Прогноз")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

axes[0].set_ylabel("Справжній клас")
axes[2].set_ylabel("Справжній клас")
fig.tight_layout()
save(fig, "fig_confusion.png")

# 12. ВАЖЛИВІСТЬ ОЗНАК
importance = sorted(metrics["importance"].items(), key=lambda kv: kv[1])
drops = [v * 100 for _, v in importance]
errors_pp = [metrics["importance_std"][k] * 100 for k, _ in importance]

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh([FEATURE_SHORT[k] for k, _ in importance], drops, xerr=errors_pp, color=ACCENT, height=0.55,
        error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "linewidth": 1})
for y, value in enumerate(drops):
    ax.text(value + max(drops) * 0.04, y + 0.28, f"{value:.1f}".replace(".", ","), va="center", color=TEXT)
ax.set_xlabel("Зниження точності MLP при перемішуванні ознаки, відсоткові пункти")
ax.set_xlim(0, max(drops) * 1.18)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig_importance.png")

# 13. ТОЧНІСТЬ vs РОЗМІР МОДЕЛІ
all_acc = [results[n]["accuracy"] * 100 for n in names]
all_params = [results[n]["n_params"] for n in names]

fig, ax = plt.subplots(figsize=(8, 4.4))
for name in names:
    x = results[name]["n_params"]
    y = results[name]["accuracy"] * 100
    ax.scatter(x, y, s=90, color=ACCENT, zorder=3, edgecolor="white", linewidth=1.5)
    ax.annotate(name, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=11, color=TEXT)
ax.set_xscale("log")
ax.set_xlim(min(all_params) / 2, max(all_params) * 5)
ax.set_ylim(np.floor(min(all_acc) - 0.5), np.ceil(max(all_acc) + 0.5))
ax.set_xlabel("Кількість збережених параметрів моделі (логарифмічна шкала)")
ax.set_ylabel("Точність на тесті, %")
fig.tight_layout()
save(fig, "fig_tradeoff.png")

with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print(f"\nFigures saved to: {output_dir}")
