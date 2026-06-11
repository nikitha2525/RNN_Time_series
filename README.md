# 🔄 Day 48 — Recurrent Neural Networks: Sequence Learning & Time Series Forecasting

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-API-D00000?style=flat-square&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Data-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Viz-11557C?style=flat-square)
![Challenge](https://img.shields.io/badge/100%20Days%20AI%2FML-Day%2048-blueviolet?style=flat-square)

**If you shuffle time series data before training, you destroy the very patterns the model is supposed to learn.**

</div>

---

## 📌 Overview

Standard neural networks treat every input independently — they have no memory. For sequential data like stock prices, weather readings, or speech, **what came before matters**. Recurrent Neural Networks solve this with a **hidden state** that carries information from one time step to the next.

Day 48 explores RNNs from first principles and applies them to a **Time Series Forecasting** task using TensorFlow's `SimpleRNN` layer.

> **Hard truth learned today:** If you shuffle time series data before training, you're destroying the very patterns the model is supposed to learn. Understanding the sequence is more important than building a complex model.

---

## 🧠 RNN vs Feedforward Neural Networks

```
FEEDFORWARD (ANN)                    RECURRENT (RNN)
                                     
  x₁ ──► Layer ──► ŷ₁               x₁ ──► RNN Cell ──► ŷ₁
  x₂ ──► Layer ──► ŷ₂                         │
  x₃ ──► Layer ──► ŷ₃               x₂ ──► RNN Cell ──► ŷ₂
                                               │
  Each input processed                x₃ ──► RNN Cell ──► ŷ₃
  independently. No memory.                    │
                                     Hidden state hₜ carries
                                     context from past steps.
```

| Property | ANN | RNN |
|---|---|---|
| Memory of past inputs | ❌ None | ✅ Hidden state |
| Handles sequences | ❌ | ✅ |
| Input order matters | ❌ | ✅ |
| Parameter sharing across time | ❌ | ✅ |
| Best for | Tabular, images | Text, time series, speech |

---

## 🔄 How RNNs Work

An RNN processes a sequence one time step at a time. At each step, it takes the **current input** and the **previous hidden state** to compute a new hidden state.

### The Recurrence Equation

$$h_t = \tanh(W_h \cdot h_{t-1} + W_x \cdot x_t + b)$$

$$\hat{y}_t = W_y \cdot h_t + b_y$$

Where:
- $x_t$ = input at time step $t$
- $h_t$ = hidden state at time step $t$ (the "memory")
- $h_{t-1}$ = hidden state from previous time step
- $W_h, W_x, W_y$ = learnable weight matrices (shared across all time steps)
- $b$ = bias
- $\hat{y}_t$ = output at time step $t$

### Unrolled Through Time

```
        x₁         x₂         x₃         x₄         x₅
        │           │           │           │           │
        ▼           ▼           ▼           ▼           ▼
h₀ ─►[RNN]─► h₁ ─►[RNN]─► h₂ ─►[RNN]─► h₃ ─►[RNN]─► h₄ ─►[RNN]─► h₅
                                                                       │
                             Same weights W_h, W_x                    ▼
                             used at every step                    Dense(1)
                                                                       │
                                                                       ▼
                                                                      ŷ (prediction)
```

> **Key insight:** Weight matrices $W_h$ and $W_x$ are **shared across all time steps** — this is what allows the model to generalize across sequences of any length.

---

## 📐 Data Reshaping for RNNs

This is the most common source of confusion when starting with RNNs. The input must be a **3D tensor**:

```
Input Shape: (samples, time_steps, features)
              │           │           │
              │           │           └── Number of variables per step
              │           │               (1 for univariate, n for multivariate)
              │           └── Number of past observations to look back
              └── Number of sequences (training examples)
```

**Example — sliding window approach:**

```
Original series:  [10, 20, 30, 40, 50, 60, 70, 80]

Window size = 3:
  Sample 1:  X = [10, 20, 30]  →  y = 40
  Sample 2:  X = [20, 30, 40]  →  y = 50
  Sample 3:  X = [30, 40, 50]  →  y = 60
  Sample 4:  X = [40, 50, 60]  →  y = 70
  Sample 5:  X = [50, 60, 70]  →  y = 80

Reshape X from (5, 3) ──► (5, 3, 1)
               (samples, time_steps)   (samples, time_steps, features)
```

---

## 🔬 What I Implemented

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler

# ─── 1. Generate / Load Time Series Data ───────────────────────────────────────
# Using a synthetic sine wave + noise as time series
timesteps = 500
t = np.linspace(0, 50, timesteps)
series = np.sin(t) + 0.1 * np.random.randn(timesteps)

# ─── 2. Normalize ──────────────────────────────────────────────────────────────
scaler = MinMaxScaler(feature_range=(0, 1))
series_scaled = scaler.fit_transform(series.reshape(-1, 1))

# ─── 3. Create Sliding Window Sequences ────────────────────────────────────────
def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)

WINDOW_SIZE = 30
X, y = create_sequences(series_scaled, WINDOW_SIZE)
# X shape: (470, 30, 1)  ← samples, time_steps, features
# y shape: (470, 1)

# ─── 4. Train / Test Split (NO SHUFFLING — preserve temporal order) ────────────
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ─── 5. Build RNN Model ─────────────────────────────────────────────────────────
model = keras.Sequential([
    keras.layers.SimpleRNN(
        units=64,
        activation='tanh',
        return_sequences=False,           # Only return final hidden state
        input_shape=(WINDOW_SIZE, 1)
    ),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1)                 # Single value regression output
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mean_squared_error',
    metrics=['mae']
)

model.summary()

# ─── 6. Train ───────────────────────────────────────────────────────────────────
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# ─── 7. Predict & Inverse Transform ────────────────────────────────────────────
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_actual = scaler.inverse_transform(y_test)

# ─── 8. Visualize ───────────────────────────────────────────────────────────────
plt.figure(figsize=(14, 5))
plt.plot(y_actual, label='Actual', color='steelblue', linewidth=1.5)
plt.plot(y_pred,   label='Predicted', color='tomato', linewidth=1.5, linestyle='--')
plt.title('Time Series Forecasting — SimpleRNN', fontsize=14)
plt.xlabel('Time Step')
plt.ylabel('Value')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/rnn_forecast.png', dpi=150)
plt.show()
```

---

## 🏗️ Model Architecture

```
Input: (batch, 30, 1)
  ↓
SimpleRNN(units=64, activation='tanh')
  → Processes 30 time steps sequentially
  → Returns final hidden state h₃₀ of shape (batch, 64)
  ↓
Dense(32, activation='relu')
  → Learns nonlinear combinations of temporal features
  ↓
Dense(1)
  → Single regression output: next time step value
  ↓
Output: (batch, 1)
```

**`return_sequences` explained:**

| Setting | Output shape | Use when |
|---|---|---|
| `return_sequences=False` | `(batch, units)` | Last layer RNN, regression/classification |
| `return_sequences=True` | `(batch, time_steps, units)` | Stacked RNNs, sequence-to-sequence tasks |

---

## 💡 Key Learnings

- **RNNs are designed specifically for sequential data** — the hidden state acts as a compressed memory of past observations
- **Previous observations influence future predictions** — the model learns how much weight to give to recent vs distant history
- **Data reshaping is critical** — `(samples, time_steps, features)` is non-negotiable before passing data to any RNN layer
- **Temporal order must be preserved** — never shuffle time series data; doing so destroys the causal structure the model needs to learn
- **Window size is a hyperparameter** — too small = short memory; too large = noise dilutes signal

---

## ⚠️ Limitations of SimpleRNN

| Limitation | Detail |
|---|---|
| Vanishing gradient | Gradients decay exponentially over long sequences — hard to learn long-range dependencies |
| Short memory | Practically effective for sequences of ~10–20 steps; struggles beyond that |
| Not bidirectional | Only sees past, not future context |
| Superseded by LSTM/GRU | For most production tasks, LSTM or GRU significantly outperforms SimpleRNN |

> **What comes next:** LSTM (Long Short-Term Memory) and GRU address the vanishing gradient problem with gating mechanisms — allowing the network to selectively remember and forget over much longer sequences.

---

## 🔁 RNN Family — Where SimpleRNN Fits

```
SimpleRNN
    │  ← Vanishing gradient on long sequences
    ▼
   LSTM  (Long Short-Term Memory)
    │  ← 3 gates: input, forget, output
    │  ← Separate cell state preserves long-term memory
    ▼
   GRU   (Gated Recurrent Unit)
    │  ← 2 gates: reset, update (simpler than LSTM)
    │  ← Similar performance, faster training
    ▼
Transformer (Attention-based)
       ← No recurrence — parallelizable
       ← State of the art for most sequence tasks (2017+)
```

---

## 🗂️ Project Structure

```
day-48-rnn-timeseries/
├── rnn_forecast.py              # Main SimpleRNN training & prediction
├── data_preparation.py          # Sliding window sequence creation
├── visualize.py                 # Forecast vs actual plotting
├── data/
│   └── timeseries_data.csv
├── outputs/
│   ├── rnn_forecast.png
│   ├── training_loss_curve.png
│   └── model_summary.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/your-username/day-48-rnn-timeseries
cd day-48-rnn-timeseries
pip install -r requirements.txt
python rnn_forecast.py
```

**Requirements:**
```
tensorflow>=2.10
numpy
pandas
scikit-learn
matplotlib
```

---

## 🔗 Part of the 100 Days AI/ML Engineer Challenge

> Day 48 of 100 — Sequence Learning with Recurrent Neural Networks

| ← Previous | Current | Next → |
|---|---|---|
| [Day 47 — ANN & Optimizers](#) | **Day 48 — RNN & Time Series** | [Day 49](#) |


---

<div align="center">
<sub>Built with curiosity · Part of #100DaysOfAIML · #RNN #DeepLearning #TimeSeriesForecasting #TensorFlow #SequenceLearning</sub>
</div>
