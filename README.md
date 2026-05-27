# SentinelFlow

SentinelFlow is a from-scratch Intrusion Detection System (IDS) engineered using pure NumPy to classify malicious network traffic. By bypassing high-level machine learning frameworks for optimization, this project explicitly implements mathematical gradient descent, vectorized forward propagation, and numerical stabilization to isolate network anomalies and cyber threats with high precision.

## 🚀 Performance Highlights

| Metric | Value |
|---|---|
| **Validation Accuracy** | `90.02%` |
| **Attack Detection Rate (Recall)** | `89.30%` — 10,120 malicious packets isolated |
| **False Alarm Rate** | `9.09%` — slashed to single digits via threshold tuning |
| **Training Loss** | `0.232525` |
| **Validation Loss** | `0.232833` — zero overfitting |

---

## ⚙️ Installation
 
```bash
git clone https://github.com/your-username/SentinelFlow.git
cd SentinelFlow
pip install -r requirements.txt
```

## 🛠️ Technical Architecture & Mathematical Foundation

This engine avoids high-level library dependencies (like Scikit-Learn or PyTorch) for its core execution loop, relying entirely on matrix-vector operations implemented via NumPy.

### 1. Vectorized Forward Propagation

Network packet vectors ($X$) are mapped to linear decision spaces via optimized weight vectors ($W$) and bias scalars ($b$). To prevent arithmetic floating-point overflow during exponential computations, predictions are numerically stabilized via clipping:

$$Z = X \cdot W + b$$

$$\hat{Y} = \sigma(Z) = \frac{1}{1 + e^{-\text{clip}(Z,\ -500,\ 500)}}$$

### 2. Binary Cross-Entropy Loss

Model error is tracked using an explicit cost function measuring log-likelihood deviation over $N$ training packets:

$$J(W, b) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y^{(i)} \log\!\left(\hat{y}^{(i)}\right) + \left(1 - y^{(i)}\right) \log\!\left(1 - \hat{y}^{(i)}\right) \right]$$

### 3. Gradient Descent Optimization

Partial derivatives are computed across the entire training partition simultaneously using matrix dot products, driving the weights down the error surface:

$$\frac{\partial J}{\partial W} = \frac{1}{N}\, X^{T} \cdot \left(\hat{Y} - Y\right)$$

$$\frac{\partial J}{\partial b} = \frac{1}{N} \sum_{i=1}^{N} \left(\hat{y}^{(i)} - y^{(i)}\right)$$

---

## 📂 Project Structure

The project maintains a clean separation of concerns, decoupling raw telemetry data, processed numerical arrays, serialized weight binaries, and tracking notebooks:

```text
.
├── data/
│   ├── UNSW_NB15_training-set.csv  # Raw source network traffic dataset
│   └── processed/                  # Normalized & split numerical data matrices
│       ├── X_train.joblib
│       ├── X_val.joblib
│       ├── y_train.joblib
│       └── y_val.joblib
├── models/                         # Serialized trained model parameters
│   └── custom_logistic_model.joblib
├── notebooks/                      # Step-by-step pipeline prototyping
│   ├── 01_EDA.ipynb                # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb      # Clean, scale, and split transformations
│   └── 03_Model_Training.ipynb     # NumPy gradient descent & evaluation loop
├── src/                            # Production executable source scripts
│   └── data_loader.py              # Modular parsing and array streaming utilities
├── requirements.txt                # Frozen Python environment dependencies
└── README.md                       # Comprehensive system documentation
```