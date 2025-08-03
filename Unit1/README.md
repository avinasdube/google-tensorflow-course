# Linear Regression Model with TensorFlow

This module demonstrates a simple linear regression model using TensorFlow/Keras to learn the relationship between input and output data.

## Overview

The code creates and trains a neural network with a single dense layer to predict outputs based on a linear relationship in the training data.

## Code Breakdown

### 1. **Imports**
```python
import tensorflow as tf
import numpy as np
from tensorflow import keras
```
- Imports TensorFlow for machine learning functionality
- NumPy for numerical array operations
- Keras for high-level neural network API

### 2. **Model Creation**
```python
model = tf.keras.Sequential([keras.layers.Dense(units=1, input_shape=[1])])
```
- Creates a sequential model (layers stacked one after another)
- Single dense layer with 1 output unit
- Input shape of [1] meaning it expects 1-dimensional input

### 3. **Model Compilation**
```python
model.compile(optimizer='sgd', loss='mean_squared_error')
```
- **Optimizer**: Stochastic Gradient Descent (SGD) for weight updates
- **Loss function**: Mean Squared Error to measure prediction accuracy

### 4. **Training Data**
```python
xs = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
ys = np.array([-2.0, 1.0, 4.0, 7.0, 10.0, 13.0], dtype=float)
```
- **xs**: Input values (features)
- **ys**: Output values (labels)
- The relationship follows: `y = 3x + 1`

### 5. **Model Training**
```python
model.fit(xs, ys, epochs=100)
```
- Trains the model for 100 epochs
- The model learns to map inputs to outputs by adjusting weights

### 6. **Prediction**
```python
print(model.predict(np.array([10.0])))
```
- Makes a prediction for input value 10.0
- Expected output should be close to `3(10) + 1 = 31`

## What the Model Learns

The training data represents a linear function `y = 3x + 1`:
- When x = -1, y = -2
- When x = 0, y = 1
- When x = 1, y = 4
- And so on...

The neural network learns this linear relationship and can predict outputs for new input values.

## Expected Result

For input `10.0`, the model should predict a value close to `31.0`, demonstrating it has learned the underlying linear pattern in the training data.

## Key Learning Points

- **Simple Neural Network**: Even a single-layer network can learn linear relationships
- **Supervised Learning**: The model learns from labeled training data (input-output pairs)
- **Gradient Descent**: The optimizer adjusts weights to minimize prediction errors
- **Generalization**: Once trained, the model can make predictions on new, unseen data
