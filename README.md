# Breast Cancer Predictor: 2-Hidden-Layer Neural Network from Scratch

A binary classifier that predicts whether a breast tumour is **malignant (1)** or **benign (0)**, built using only NumPy. Forward propagation, backpropagation and gradient descent are all written by hand, without TensorFlow or PyTorch. The model is then compared with scikit-learn's Logistic Regression.

Everything is in one notebook: `2_layer_nn.ipynb`.

## Dataset

[Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) from the UCI Machine Learning Repository.

- 569 samples, 30 numeric features (radius, texture, perimeter, area, smoothness and so on, measured from images of cell nuclei)
- Label: `M` (malignant) is mapped to `1`, `B` (benign) to `0`
- The two columns that are not features (ID and diagnosis) are dropped, leaving 30 inputs

## Preprocessing

1. 80/20 train/test split (455 training and 114 test samples, `random_state=100`)
2. Standardization with `StandardScaler`, **fit on the training data only** so no information from the test set leaks into training
3. Data is arranged as `(features, samples)`, so `x_train` is `(30, 455)` and `y_train` is `(1, 455)`

## Model Architecture

```
Input (30)  ->  Dense 16 + ReLU  ->  Dense 8 + ReLU  ->  Dense 1 + Sigmoid  ->  P(malignant)
```

| Layer | Weights | Bias | Activation |
|-------|---------|------|------------|
| Hidden 1 | W1 (30, 16) | b1 (16, 1) | ReLU |
| Hidden 2 | W2 (16, 8) | b2 (8, 1) | ReLU |
| Output | W3 (8, 1) | b3 (1, 1) | Sigmoid |

- **Initialization:** weights are drawn from a normal distribution scaled by 0.1, and biases start at zero.
- **Loss:** binary cross-entropy, with predictions clipped to avoid `log(0)`.
- **Optimizer:** full-batch gradient descent (all 455 samples per update), learning rate `0.1`, 500 epochs.
- **Prediction:** a sample is classified as malignant if the output probability is at least 0.5.

## How It Works

**Forward pass.** For each layer, `Z = Wᵀ·A + b`, followed by ReLU (hidden layers) or Sigmoid (output).

**Backward pass.** Because the output is a sigmoid trained with cross-entropy loss, the error at the output simplifies to `δ3 = A3 − y`. The error is then passed back through each layer:

- `δ2 = (W3 · δ3) ⊙ ReLU'(Z2)`
- `δ1 = (W2 · δ2) ⊙ ReLU'(Z1)`
- For each layer, `dW = A_prev · δᵀ / N` and `db = sum(δ) / N`

**Update.** `W = W − lr · dW` and `b = b − lr · db`, for all three layers at once.

## Results

| Model | Train accuracy | Test accuracy |
|-------|---------------:|--------------:|
| Neural network (from scratch) | 98.90% | 96.49% |
| Logistic Regression (scikit-learn) | 99.34% | 97.37% |

The exact neural network numbers vary slightly between runs because the initial weights are random.

## Learning Rate Experiment

The same network was trained for 500 epochs at three learning rates. Accuracy below is on the training set.

| Learning rate | Train accuracy | What happened |
|--------------:|---------------:|---------------|
| 0.001 | 89.23% | Steps are too small. The model is learning in the right direction but is too slow to finish in 500 epochs (underfitting). |
| 0.1 | 98.90% | Steps are the right size. Loss falls steadily and levels off. |
| 10.0 | 64.18% | Steps are far too large. Each update overshoots the minimum and the weights blow up, so the model gives the same answer for every sample. 64% is just the share of benign samples, which is what "always predict benign" scores. |

## Comparison with Logistic Regression

On this dataset, Logistic Regression performs as well as the neural network, and slightly better in this run. The dataset is small, with only 30 features, and the two classes are nearly linearly separable, so a simple linear model is enough. A neural network should pull ahead when there are many more features or when the decision boundary is strongly non-linear.

## Running the Notebook

Requirements: Python 3, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `jupyter`.

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook 2_layer_nn.ipynb
```

Before running, change the `pd.read_csv(...)` path in the second cell so it points to your copy of `wdbc.data`. Then run all cells in order.

## Notebook Contents

1. Load and prepare the data
2. Train/test split and normalization
3. Activation functions, loss and derivatives
4. Parameter initialization
5. Forward propagation
6. Backpropagation and parameter updates
7. Training loop, prediction and accuracy
8. Loss vs epochs plot
9. Learning rate experiment
10. Comparison with Logistic Regression
