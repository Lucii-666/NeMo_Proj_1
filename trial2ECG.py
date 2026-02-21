import sys
import numpy as np

from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg

# =============================
# CONFIG
# =============================
NUM_PATIENTS = 10
SAMPLING_RATE = 250
DURATION_SECONDS = 20
ROLLING_WINDOW_SEC = 5
NOISE_LEVEL = 0.02

TOTAL_SAMPLES = DURATION_SECONDS * SAMPLING_RATE
WINDOW_SIZE = ROLLING_WINDOW_SEC * SAMPLING_RATE

# =============================
# ECG GENERATOR
# =============================
def generate_ecg(condition):

    if condition == "Normal":
        base_hr = np.random.randint(60, 90)
    elif condition == "Tachycardia":
        base_hr = np.random.randint(100, 140)
    else:
        base_hr = np.random.randint(40, 55)

    t = np.linspace(0, DURATION_SECONDS, TOTAL_SAMPLES)
    ecg = np.zeros_like(t)

    beat_times = []
    current_time = 0

    while current_time < DURATION_SECONDS:
        beat_interval = 60 / base_hr
        beat_times.append(current_time)
        current_time += beat_interval

    for beat in beat_times:
        ecg += np.exp(-((t - beat - 0.1) ** 2) / 0.001) * 0.1
        ecg += np.exp(-((t - beat - 0.2) ** 2) / 0.0001) * -0.15
        ecg += np.exp(-((t - beat - 0.21) ** 2) / 0.00005) * 1.2
        ecg += np.exp(-((t - beat - 0.23) ** 2) / 0.0001) * -0.25
        ecg += np.exp(-((t - beat - 0.35) ** 2) / 0.002) * 0.3

    ecg += np.random.normal(0, NOISE_LEVEL, TOTAL_SAMPLES)

    return ecg


# =============================
# CREATE QT APP
# =============================
app = QtWidgets.QApplication(sys.argv)
win = pg.GraphicsLayoutWidget(title="ECG Monitoring Dashboard")
win.resize(1200, 800)
win.show()

plots = []
curves = []
signals = []

# Generate signals
conditions = ["Normal", "Tachycardia", "Bradycardia"]

for i in range(NUM_PATIENTS):
    signal = generate_ecg(np.random.choice(conditions))
    signals.append(signal)

# Create 5x2 grid layout
for i in range(NUM_PATIENTS):
    row = i // 2
    col = i % 2

    p = win.addPlot(row=row, col=col)
    p.setYRange(-1.5, 1.5)
    p.setTitle(f"Patient {i}")
    curve = p.plot(pen='g')

    plots.append(p)
    curves.append(curve)

# =============================
# REAL-TIME UPDATE LOOP
# =============================
index = 0

def update():
    global index

    for i in range(NUM_PATIENTS):

        start = max(0, index - WINDOW_SIZE)
        curves[i].setData(signals[i][start:index])

    index += 1

    if index >= TOTAL_SAMPLES:
        timer.stop()
        print("✅ Simulation Complete")

# Timer for real-time streaming
timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(int(1000 / SAMPLING_RATE))  # 250 Hz

sys.exit(app.exec_())
