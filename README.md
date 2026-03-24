# Build a Neural Network from Scratch

No TensorFlow/PyTorch, only NumPy and math.

## Objective

Today, many people can build neural networks with high-level libraries, but it is harder to understand what happens at a low level.

This repository shows how to build and train a neural network from scratch, step by step.

## Problem Statement

- Example task: classify handwritten digits using the MNIST dataset.
- MNIST contains digit images from 0 to 9.
    - Samples: 10,000 rows
    - Features: $28 \times 28 = 784$ columns (pixels)
    - Dataset link: [MNIST Dataset - Hojjat Khodabakhsh](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)
- Classification means: learn from labeled data, then predict the label for new data.

## Math Explanation

### 1. Data Representation

- Dataset matrix: $X \in \mathbb{R}^{784 \times m}$
    - Each column is one image.
    - Each row is one pixel position across images.
    - Example: $X[1][2]$ is pixel 1 of image 2.

### 2. Network Structure

- Input layer: 784 nodes (pixels)
- Hidden layer: 10 nodes
- Output layer: 10 nodes (probability for each class 0 to 9)

### 3. Training Pipeline

#### Forward Propagation

- Input: $A^{[0]} = X$
- Layer 1:
    - $Z^{[1]} = W^{[1]}A^{[0]} + b^{[1]}$
    - $A^{[1]} = \text{ReLU}(Z^{[1]})$
- Layer 2:
    - $Z^{[2]} = W^{[2]}A^{[1]} + b^{[2]}$
    - $A^{[2]} = \text{softmax}(Z^{[2]})$

#### Backpropagation

- $dZ^{[2]} = A^{[2]} - Y$
- $dW^{[2]} = \frac{1}{m} dZ^{[2]} (A^{[1]})^T$
- $db^{[2]} = \frac{1}{m} \sum dZ^{[2]}$
- $dZ^{[1]} = (W^{[2]})^T dZ^{[2]} \odot g'(Z^{[1]})$
- $dW^{[1]} = \frac{1}{m} dZ^{[1]} (A^{[0]})^T$
- $db^{[1]} = \frac{1}{m} \sum dZ^{[1]}$

#### Parameter Update

With learning rate $\alpha$:

- $W^{[1]} := W^{[1]} - \alpha dW^{[1]}$
- $b^{[1]} := b^{[1]} - \alpha db^{[1]}$
- $W^{[2]} := W^{[2]} - \alpha dW^{[2]}$
- $b^{[2]} := b^{[2]} - \alpha db^{[2]}$

Repeat forward propagation, backpropagation, and parameter update for many iterations.

## Coding

Implementation is provided in the notebook [main.ipynb](main.ipynb).

## Results

Update this section with:

- Training accuracy
- Validation/Test accuracy
- Sample predictions


