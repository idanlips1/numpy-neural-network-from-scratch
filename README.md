# Neural Network from Scratch with NumPy

## Overview

This project builds and trains a fully connected neural network using NumPy rather than a deep-learning framework. It implements the forward and backward passes for affine and ReLU layers, combines them into a three-layer classifier, and evaluates the model on birds, cats, and deer from CIFAR-10.

## Problem Statement

Deep-learning libraries automate gradient calculation and parameter updates, which can hide the mechanics of learning. This project exposes those mechanics by implementing each layer, derivative, loss, and optimization step directly, then testing whether a nonlinear network improves on a linear image-classification baseline.

## Key Concepts Covered

- Modular forward and backward propagation
- Fully connected layers
- ReLU activation
- Softmax cross-entropy
- L2 regularization
- Mini-batch stochastic gradient descent
- Numerical gradient checking
- Hyperparameter search
- Multi-seed stability analysis
- Learning curves and macro-averaged metrics

## Approach

CIFAR-10 is filtered to three classes and split into training, validation, and test sets. Images are passed as raw pixel features to a network with two ReLU hidden layers and a linear output layer:

```text
input -> fully connected -> ReLU -> fully connected -> ReLU -> fully connected -> softmax
```

The project first validates individual layer operations against expected values and numerical gradients. It then trains the complete network, searches over learning rate, hidden width, and regularization strength, and evaluates stability across random seeds.

## Implementation Details

- `fc_forward` and `fc_backward` implement affine transformations and their derivatives.
- `relu_forward` and `relu_backward` implement the nonlinear activation and gradient mask.
- Combined affine-ReLU helpers compose reusable layers.
- `ThreeLayerNet` stores parameters, performs forward and backward propagation, and updates weights using SGD.
- Softmax cross-entropy and L2 penalties are implemented with vectorized NumPy operations.
- Unit-style assertions and numerical gradients validate layer correctness.
- A 32-model search compares two learning rates, four hidden sizes, and four regularization values.
- Macro F1 is measured across three seeds, followed by a learning-curve experiment using 10%, 30%, 50%, and 100% of the training data.

## Results

The strongest saved configuration used a learning rate of `0.001`, hidden width of `256`, and no L2 regularization. It achieved:

- 69.55% training accuracy
- 62.90% validation accuracy
- 62.20% test accuracy

Across three random seeds, the saved macro-F1 scores were `0.5825`, `0.5404`, and `0.5997`, producing a mean of `0.5742 ± 0.0249`.

The learning-curve outputs are not monotonic, so conclusions about saturation should be treated as exploratory rather than definitive. Results apply to a three-class subset of CIFAR-10 and a fully connected model trained on raw pixels.

## Technologies and Libraries Used

- Python
- NumPy
- Matplotlib
- scikit-learn metrics
- Jupyter Notebook
- CIFAR-10

## Project Structure

```text
.
├── README.md
├── three-layer-neural-network.ipynb
├── requirements.txt
└── .gitignore
```

## How to Run the Project

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab three-layer-neural-network.ipynb
```

Run the notebook from top to bottom. It downloads CIFAR-10 into `datasets/cifar10/` when the dataset is not already present. The full hyperparameter search trains 32 networks and may take several minutes.

## Example Usage

```python
model = ThreeLayerNet(
    input_size=32 * 32 * 3,
    hidden_size=256,
    output_size=3,
)

history = model.train(
    X_train,
    y_train,
    X_val,
    y_val,
    learning_rate=1e-3,
    reg=0,
    num_iters=1500,
    batch_size=200,
)
```

## Key Takeaways

- Backpropagation becomes easier to reason about when layers expose consistent forward and backward interfaces.
- Numerical gradient checks catch derivative mistakes before full-model training.
- ReLU networks learn nonlinear boundaries that outperform linear raw-pixel baselines on this task.
- Hyperparameter selection must use validation data rather than the final test set.
- Repeated runs are necessary to distinguish a stable improvement from random initialization effects.

## Project Origin

This project originated as Deep Learning coursework at Reichman University and was reorganized for portfolio presentation. The notebook's code cells and saved results remain unchanged.

