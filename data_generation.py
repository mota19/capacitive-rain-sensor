import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

SEED = 42
rng = np.random.default_rng(SEED)

N_TRAIN = 3000
N_VALIDATION = 750
N_TEST = 750

FS = 20  # Hz

DURATION = 10  # seconds

N_POINTS = FS * DURATION

C0 = 100.0  # pF

ADC_STEP = 0.05  # pF, крок квантування АЦП (формула 2.12)

BASELINE_TIME = 1.0  # s, вікно для базової лінії (до початку дощу)

SMOOTH_WINDOW = 9  # відліків, згладжування для виділення ВЧ-складової

PEAK_HEIGHT = 0.5  # pF, мінімальний поріг детектування краплі

PEAK_NOISE_FACTOR = 4  # адаптивний поріг

T = np.arange(N_POINTS) / FS

CLASSES = {
    0: "dry",
    1: "light_rain",
    2: "moderate_rain",
    3: "heavy_rain",
}

# ПАРАМЕТРИ ДАВАЧА (навчальна вибірка використовує TRAIN_SENSOR)
TRAIN_SENSOR = {
    "k": [(80, 120)],          # чутливість, пФ
    "tau": [(2.0, 6.0)],       # стала часу стікання води, с
    "noise": [(0.05, 0.20)],   # СКВ гаусового шуму, пФ
}

NEW_SENSOR = {
    "k": [(60, 80), (120, 150)],
    "tau": [(1.0, 2.0), (6.0, 9.0)],
    "noise": [(0.20, 0.40)],
}

def sample_range(intervals):
    if len(intervals) == 1:
        return rng.uniform(*intervals[0])

    widths = np.array([b - a for a, b in intervals])
    a, b = intervals[rng.choice(len(intervals), p=widths / widths.sum())]
    return rng.uniform(a, b)

def generate_signal(class_id, return_components=False, sensor=TRAIN_SENSOR):
    sensor_offset = rng.normal(0, 0.5)
    noise_sigma = sample_range(sensor["noise"])
    initial_water = rng.uniform(0, 0.05)
    water = np.full(N_POINTS, initial_water)
    tau = sample_range(sensor["tau"])
    if class_id == 0:
        rain_rate = 0.0
        n_drops = 0
    elif class_id == 1:
        # СЛАБКИЙ ДОЩ
        rain_rate = rng.uniform(0.01, 0.06)

        n_drops = rng.poisson(rng.uniform(3, 13))
    elif class_id == 2:
        # ПОМІРНИЙ ДОЩ
        rain_rate = rng.uniform(0.025, 0.11)

        n_drops = rng.poisson(rng.uniform(7, 22))
    else:
        # СИЛЬНИЙ ДОЩ
        rain_rate = rng.uniform(0.05, 0.16)

        n_drops = rng.poisson(rng.uniform(13, 30))

    # ПОЧАТОК ДОЩУ
    rain_start = rng.uniform(1.0, 4.0)
    # ДИНАМІКА НАКОПИЧЕННЯ ВОДИ: dh/dt = rain_rate - h/tau
    for i in range(1, N_POINTS):
        if T[i] >= rain_start:
            incoming = rain_rate
        else:
            incoming = 0.0
        water[i] = water[i - 1] + (incoming - water[i - 1] / tau) / FS

    # ІМПУЛЬСИ ВІД ОКРЕМИХ КРАПЕЛЬ
    drop_signal = np.zeros(N_POINTS)

    if class_id > 0:
        valid_start = int(rain_start * FS)

        for _ in range(n_drops):
            # Момент падіння краплі
            center = rng.integers(valid_start, N_POINTS)
            # Амплітуда краплі в pF
            if class_id == 1:
                amplitude = rng.uniform(0.5, 3.0)
            elif class_id == 2:
                amplitude = rng.uniform(1.0, 5.0)
            else:
                amplitude = rng.uniform(2.0, 8.0)
            width = rng.uniform(0.05, 0.18)
            # Гаусів імпульс
            drop_signal += amplitude * np.exp(-0.5 * ((T - T[center]) / width) ** 2)

    # КОЕФІЦІЄНТ ВПЛИВУ ВОДИ НА ЄМНІСТЬ
    k = sample_range(sensor["k"])
    drift_amplitude = rng.uniform(-0.5, 0.5)

    drift_period = rng.uniform(8, 20)

    drift = drift_amplitude * np.sin(2 * np.pi * T / drift_period)
    # ВИМІРЮВАЛЬНИЙ ШУМ
    noise = rng.normal(0, noise_sigma, N_POINTS)

    # ІМПУЛЬСНІ ЕЛЕКТРОМАГНІТНІ ЗАВАДИ
    n_spikes = rng.poisson(0.5)

    spike_positions = rng.integers(0, N_POINTS, n_spikes)

    noise[spike_positions] += rng.choice([-1, 1], n_spikes) * rng.uniform(1.0, 4.0, n_spikes)

    # ФІНАЛЬНИЙ СИГНАЛ (формула 2.9)
    C = C0 + sensor_offset + k * water + drop_signal + drift + noise
    C = np.round(C / ADC_STEP) * ADC_STEP

    if return_components:
        return C, {
            "water": C0 + sensor_offset + k * water,
            "drops": drop_signal,
            "drift": drift,
            "noise": noise,
            "rain_start": rain_start,
        }
    return C

# 4. ВИДІЛЕННЯ 4 ОЗНАК
def extract_features(C):
    # Відносна зміна ємності
    baseline = np.mean(C[:int(BASELINE_TIME * FS)])

    delta_C = C - baseline

    # Середня зміна ємності (‾ΔC)
    mean_delta = np.mean(delta_C)

    # 1. Стандартне відхилення (σ_C)
    std_delta = np.std(delta_C)

    # Коефіцієнт варіації (V_C)
    variation = std_delta / (abs(mean_delta) + 1e-6)

    # 2. Швидкість зміни ємності (dC/dt)
    window = max(3, len(C) // 10)

    start_mean = np.mean(C[:window])

    end_mean = np.mean(C[-window:])

    slope = (end_mean - start_mean) / DURATION

    # Високочастотна складова: сигнал мінус згладжений сигнал
    hf = C - uniform_filter1d(C, SMOOTH_WINDOW)

    # Рівень шуму давача (σ_b), оцінений на сухому склі
    noise_floor = np.sqrt(np.mean(hf[:int(BASELINE_TIME * FS)] ** 2))

    # 3. Енергія ВЧ-складової (E_C) з відніманням енергії шуму
    hf_energy_raw = np.sqrt(np.mean(hf ** 2))

    hf_energy = np.sqrt(max(hf_energy_raw ** 2 - noise_floor ** 2, 0.0))

    # 4. Кількість піків - крапель (peaks) з адаптивним порогом
    peak_threshold = max(PEAK_HEIGHT, PEAK_NOISE_FACTOR * noise_floor)

    n_peaks = len(find_peaks(hf, height=peak_threshold, distance=2)[0])

    n_peaks_raw = len(find_peaks(hf, height=PEAK_HEIGHT, distance=2)[0])

    return {
        "mean_delta_C_pF": mean_delta,
        "std_delta_C_pF": std_delta,
        "slope_pF_per_s": slope,
        "variation": variation,
        "hf_energy_pF": hf_energy,
        "n_peaks": n_peaks,
        "hf_energy_raw_pF": hf_energy_raw,
        "n_peaks_raw": n_peaks_raw,
        "noise_floor_pF": noise_floor,
    }

# 5. ГЕНЕРАЦІЯ DATASET
def generate_dataset(n_per_class, sensor=TRAIN_SENSOR):
    rows = []
    for class_id, class_name in CLASSES.items():
        for _ in range(n_per_class):
            signal = generate_signal(class_id, sensor=sensor)

            features = extract_features(signal)
            # Додаємо клас
            rows.append({**features, "class_id": class_id, "class": class_name})

    df = pd.DataFrame(rows)

    # Перемішування
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    return df

# 6. СТВОРЕННЯ TRAIN / VALIDATION / TEST
print("Generating train dataset...")

train = generate_dataset(N_TRAIN)

print("Generating validation dataset...")

validation = generate_dataset(N_VALIDATION)

print("Generating test dataset...")

test = generate_dataset(N_TEST)

output_dir = Path("rain_sensor_dataset")

output_dir.mkdir(exist_ok=True)

train.to_csv(output_dir / "train.csv", index=False)

validation.to_csv(output_dir / "validation.csv", index=False)

test.to_csv(output_dir / "test.csv", index=False)

SHIFTED_TESTS = {
    "test_new_k": {**TRAIN_SENSOR, "k": NEW_SENSOR["k"]},
    "test_new_tau": {**TRAIN_SENSOR, "tau": NEW_SENSOR["tau"]},
    "test_new_noise": {**TRAIN_SENSOR, "noise": NEW_SENSOR["noise"]},
    "test_new_sensor": NEW_SENSOR,
}

for name, sensor in SHIFTED_TESTS.items():
    print(f"Generating {name}...")
    generate_dataset(N_TEST, sensor=sensor).to_csv(output_dir / f"{name}.csv", index=False)


all_data = pd.concat(
    [
        train.assign(split="train"),
        validation.assign(split="validation"),
        test.assign(split="test"),
    ],
    ignore_index=True
)

all_data.to_csv(output_dir / "all_data.csv", index=False)

summary = all_data.groupby("class")[["std_delta_C_pF", "slope_pF_per_s", "hf_energy_pF", "n_peaks"]].mean()

summary.to_csv(output_dir / "feature_means_by_class.csv")

# 6. РЕЗУЛЬТАТ
print()
print("=" * 50)
print("DATASET GENERATED")
print("=" * 50)

print(f"Train:      {len(train)}")
print(f"Validation: {len(validation)}")
print(f"Test:       {len(test)}")
print(f"Total:      {len(all_data)}")

print()
print("Mean features by class:")
print(summary.round(3))

print()
print(f"Files saved to: {output_dir}")
