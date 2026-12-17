# Customer Churn Prediction using an ANN

A beginner-friendly web app that predicts whether a bank customer will leave ("churn"),
built with TensorFlow/Keras, Scikit-Learn and Streamlit.

## Project structure

```
customer-churn-prediction-ann/
├── app.py                  Streamlit dashboard (3 tabs)
├── train.py                Preprocessing, ANN training, evaluation, saving
├── preprocessing.py        Encoding steps shared by train.py and app.py
├── plots.py                Charts shared by train.py and app.py
├── requirements.txt        Pinned dependencies
├── data/
│   ├── generate_data.py    Synthetic data generator
│   └── churn_data.csv      10,000 synthetic customers
├── models/                 Saved model, encoders, scaler, metrics
├── outputs/                Training plots (PNG)
└── .streamlit/config.toml  App theme
```

## Setup and run

You need **Python 3.10, 3.11, 3.12 or 3.13** (64-bit). TensorFlow 2.20 does not support 3.14.

1. Unzip and open a terminal in the project folder:
   ```bash
   cd customer-churn-prediction-ann
   ```
2. Create a virtual environment (recommended).

   macOS / Linux:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
   Windows:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install, train, launch:
   ```bash
   pip install -r requirements.txt
   python train.py
   streamlit run app.py
   ```
4. Open http://localhost:8501 if the browser does not open by itself.

To rebuild the dataset: `python data/generate_data.py`, then run `train.py` again.

A message about CUDA or GPU from TensorFlow is harmless: the model trains on the CPU.
On Windows, if TensorFlow fails to install with a "path too long" error, move the
folder somewhere shorter, such as `C:\churn`.

## How it works

1. **Data:** 10 input features plus the target `Exited` (1 = left).
2. **Split:** 70% train, 15% validation, 15% test, stratified by the target.
3. **Encoding:** Gender is label encoded; Geography is one-hot encoded.
4. **Scaling:** `StandardScaler`, fitted on the training data only (no data leakage).
5. **Model:** `12 inputs → Dense 64 (ReLU) → Dropout 0.3 → Dense 32 (ReLU) → Dropout 0.2
   → Dense 16 (ReLU) → Dense 1 (Sigmoid)`
6. **Training:** Adam, binary cross-entropy, early stopping.

## Reading the results

With the included data, test accuracy is about 82%. Always answering "stays" already
scores about 78%, so accuracy alone overstates the model. ROC-AUC (about 0.81) is a
better summary. Recall at the 50% cut-off is about 41%: the model misses more than
half of the churners. A bank that wants to catch more of them could lower the cut-off
(accepting more false alarms) or train with `class_weight`. Your numbers may differ
slightly on another computer.

The data is **synthetic**. The model learns patterns written into the generator, so do
not use it for decisions about real customers.

## Interview guide

### ANN layers
An ANN is a stack of layers of "neurons". Each neuron computes
`activation(weights · inputs + bias)`.
- **Input layer:** one value per feature (12 here: 9 other features + 3 country columns).
- **Hidden layers:** learn combinations of features, e.g. "inactive AND in Germany".
- **Output layer:** one neuron that gives the churn probability.

Training repeats: forward pass (predict) → loss (how wrong) → backpropagation (which
weights caused the error) → optimizer update.

**Parameter count** of a Dense layer = `(inputs × neurons) + neurons`.
First layer: `12 × 64 + 64 = 832`.

### ReLU vs. Sigmoid
| | ReLU | Sigmoid |
|---|---|---|
| Formula | `max(0, x)` | `1 / (1 + e^-x)` |
| Output range | 0 to infinity | 0 to 1 |
| Used here | Hidden layers | Output layer |
| Strength | Fast; gradient does not shrink for positive inputs | Output reads as a probability |
| Weakness | A neuron can get stuck at 0 ("dying ReLU") | Gradient vanishes for large or small inputs |

*Why not Sigmoid everywhere?* Its gradient is at most 0.25, so multiplying it through
many layers can make learning very slow (vanishing gradient).

### Dropout
During training, Dropout randomly sets a fraction of a layer's outputs to zero (30% and
20% here). The network cannot depend on any one neuron, so it generalizes better. It is
switched off at prediction time; Keras scales the values during training to compensate.
In the app, compare the two loss charts: without Dropout, validation loss climbs away
from training loss.

### Adam optimizer
Adam (Adaptive Moment Estimation) is gradient descent with two improvements:
- **Momentum:** a running average of past gradients, which smooths the path.
- **Adaptive step size:** a running average of squared gradients, which gives each
  weight its own effective learning rate.

It usually works well with the default learning rate of 0.001.

### Quick questions
- **Why scale features?** Large-valued columns would otherwise dominate the updates.
- **Why fit the scaler on training data only?** Test data must stay unseen.
- **Why one-hot encode Geography?** Numbers like 0, 1, 2 would imply a false order.
- **Why binary cross-entropy?** It heavily penalizes confident wrong probabilities.
- **What is early stopping?** Stop when validation loss stops improving and keep the best weights.
- **Precision vs. recall?** Precision: how many flagged customers really leave.
  Recall: how many leavers were flagged.
- **Why is the test score more honest than the validation score?** The validation set
  chose the stopping epoch, while the test set played no part in training.
