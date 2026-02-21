import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import time

from nemo_microservices.data_designer.essentials import (
    DataDesignerConfigBuilder,
    InferenceParameters,
    ModelConfig,
    NeMoDataDesignerClient,
    SamplerColumnConfig,
    SamplerType,
    CategorySamplerParams,
    PersonSamplerParams,
)

# =====================================
# CONFIGURATION
# =====================================
NUM_PATIENTS = 10
DURATION_SECONDS = 20
SAMPLING_RATE = 250
NOISE_LEVEL = 0.02
ROLLING_WINDOW_SEC = 5

# =====================================
# CONNECT TO NEMO
# =====================================
client = NeMoDataDesignerClient(
    base_url="https://ai.api.nvidia.com/v1/nemo/dd",
    default_headers={"Authorization": "Bearer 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"}
)

model_alias = "ecg-model"

model_configs = [
    ModelConfig(
        alias=model_alias,
        model="openai/gpt-oss-20b",
        inference_parameters=InferenceParameters(
            temperature=0.5,
            top_p=0.9,
            max_tokens=500,
        ),
    )
]

builder = DataDesignerConfigBuilder(model_configs)

builder.add_column(
    SamplerColumnConfig(
        name="patient",
        sampler_type=SamplerType.PERSON,
        params=PersonSamplerParams(age_range=[18, 80]),
    )
)

builder.add_column(
    SamplerColumnConfig(
        name="heart_condition",
        sampler_type=SamplerType.CATEGORY,
        params=CategorySamplerParams(
            values=["Normal", "Tachycardia", "Bradycardia"],
        ),
    )
)

preview = client.preview(builder, num_records=NUM_PATIENTS)
metadata_df = preview.dataset.copy()

metadata_df = pd.concat(
    [metadata_df.drop(columns=["patient"]),
     metadata_df["patient"].apply(pd.Series)],
    axis=1
)

# =====================================
# ECG GENERATOR
# =====================================
def generate_ecg(duration, sampling_rate, condition):

    if condition == "Normal":
        base_hr = np.random.randint(60, 90)
    elif condition == "Tachycardia":
        base_hr = np.random.randint(100, 140)
    else:
        base_hr = np.random.randint(40, 55)

    total_samples = duration * sampling_rate
    t = np.linspace(0, duration, total_samples)
    ecg = np.zeros_like(t)

    beat_times = []
    current_time = 0

    while current_time < duration:
        beat_interval = 60 / base_hr
        beat_times.append(current_time)
        current_time += beat_interval

    for beat in beat_times:
        ecg += np.exp(-((t - beat - 0.1) ** 2) / 0.001) * 0.1
        ecg += np.exp(-((t - beat - 0.2) ** 2) / 0.0001) * -0.15
        ecg += np.exp(-((t - beat - 0.21) ** 2) / 0.00005) * 1.2
        ecg += np.exp(-((t - beat - 0.23) ** 2) / 0.0001) * -0.25
        ecg += np.exp(-((t - beat - 0.35) ** 2) / 0.002) * 0.3

    ecg += np.random.normal(0, NOISE_LEVEL, total_samples)

    return t, ecg, base_hr


# =====================================
# PRE-GENERATE ALL PATIENT SIGNALS
# =====================================
patients_data = []

for idx, row in metadata_df.iterrows():
    t, ecg_signal, hr = generate_ecg(
        DURATION_SECONDS,
        SAMPLING_RATE,
        row["heart_condition"]
    )
    patients_data.append((row, t, ecg_signal, hr))

# =====================================
# LIVE MULTI-PLOT SETUP
# =====================================
plt.ion()
fig, axes = plt.subplots(5, 2, figsize=(12, 10))
axes = axes.flatten()

lines = []

for i in range(NUM_PATIENTS):
    line, = axes[i].plot([], [])
    axes[i].set_ylim(-1.5, 1.5)
    axes[i].set_title(f"Patient {i}")
    lines.append(line)

window_size = ROLLING_WINDOW_SEC * SAMPLING_RATE
total_samples = DURATION_SECONDS * SAMPLING_RATE

# =====================================
# SINGLE TIME LOOP (SIMULTANEOUS)
# =====================================
for i in range(total_samples):

    for p in range(NUM_PATIENTS):

        row, t, ecg_signal, hr = patients_data[p]

        start_idx = max(0, i - window_size)
        x_data = t[start_idx:i]
        y_data = ecg_signal[start_idx:i]

        lines[p].set_data(x_data, y_data)

        if len(x_data) > 0:
            axes[p].set_xlim(x_data[0], x_data[-1])

    fig.canvas.draw()
    fig.canvas.flush_events()
    print(i," ",p,"\n")
    time.sleep(1 / SAMPLING_RATE)

plt.ioff()
plt.show()

print("✅ 10 Patients Simulated in Parallel Successfully!")
