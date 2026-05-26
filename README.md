# Multi-Layer Perceptron (MLP) from Scratch

A pure Python implementation of a feedforward Artificial Neural Network (Multi-Layer Perceptron) built completely from scratch using only `NumPy`. 

This project was developed to gain a deep, mathematical understanding of how neural networks learn, completely bypassing high-level frameworks like TensorFlow or PyTorch. It successfully trains a model to solve the non-linear **XOR problem** by calculating gradients manually via the chain rule.

## 🧠 Key Features
* **No ML Frameworks:** Built entirely using matrix operations in NumPy.
* **Forward Propagation:** Implements weighted sums and activation functions.
* **Backpropagation:** Manually calculates gradients for weight and bias updates.
* **Gradient Descent:** Optimizes the network to minimize Mean Squared Error (MSE).
* **Visualization:** Plots the training loss curve over epochs using Matplotlib.

## 📐 Network Architecture
The network is designed with a **2-4-1 architecture** to handle the XOR logic gate:
* **Input Layer:** 2 neurons (for the two binary inputs)
* **Hidden Layer:** 4 neurons (to capture non-linear decision boundaries)
* **Output Layer:** 1 neuron (to output a probability between 0 and 1)
* **Activation Function:** Sigmoid `f(x) = 1 / (1 + e^-x)`
* **Loss Function:** Mean Squared Error (MSE)

## 🚀 How to Run the Project

### Prerequisites
Make sure you have Python installed, along with the following libraries:
```bash
pip install numpy matplotlib
