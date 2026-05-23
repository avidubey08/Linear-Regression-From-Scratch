# Linear Regression From Scratch Using Gradient Descent

This project implements **Linear Regression from scratch using NumPy**, without using any machine learning libraries like Scikit-Learn.

The purpose of this project was to understand how Linear Regression works internally, including the mathematics behind **prediction, optimization, loss minimization, and gradient descent**.

Instead of using prebuilt ML models, everything is implemented manually to better understand the concepts.

---

## Project Overview

The model learns the relationship between input and output data using the Linear Regression equation:

\[
\hat{y} = \theta_0 + \theta_1x
\]

Where:

- **θ₀** → intercept (bias term)
- **θ₁** → slope (weight)
- **x** → input feature
- **ŷ** → predicted value

The model is trained using **Gradient Descent** to optimize theta values and minimize prediction error.

---

## Features Implemented

- Random dataset generation using NumPy
- Manual implementation of Linear Regression
- Bias term addition
- Prediction function using matrix multiplication
- Gradient Descent optimization
- Mean Squared Error (MSE)
- R² Score evaluation
- Learning rate comparison

---

## Mathematical Concepts Used

### 1. Linear Regression Formula

```math
\hat{y} = \theta_0 + \theta_1x
```

---

### 2. Cost Function (Mean Squared Error)

The model minimizes prediction error using MSE:

```math
J(\theta) = \frac{1}{n}\sum(y - \hat{y})^2
```

This measures how far predictions are from actual values.

Smaller error = better model.

---

### 3. Gradient Descent

Theta values are updated using Gradient Descent:

```math
\theta = \theta - \alpha \nabla J(\theta)
```

Where:

- **θ** → parameters
- **α** → learning rate
- **∇J(θ)** → gradient of the loss function

The objective is to move toward the minimum loss.

---

## Dataset

Synthetic data is generated using:

```python
y = 2x + 1 + noise
```

The expected optimized theta values should be approximately:

```text
θ₀ ≈ 1
θ₁ ≈ 2
```

since the original relationship in the generated data is close to:

```text
y = 2x + 1
```

---

## Learning Rate Comparison

### Learning Rate = 0.01

The model learns slowly and does not fully converge within 1000 iterations.

```text
Optimized Theta:
[[1.2867741 ]
 [1.42977016]]

Mean Squared Error: 0.0324983517558521
R2 Score: 0.9051413475008165
```

---

### Learning Rate = 0.1

The model converges much better and reaches values closer to the expected equation.

```text
Optimized Theta:
[[1.02195267]
 [1.95314707]]

Mean Squared Error: 0.008065913796107277
R2 Score: 0.9764565994109061
```

This experiment helped demonstrate how **learning rate affects convergence in Gradient Descent**.

---

## Technologies Used

- Python
- NumPy

---

## Project Structure

```text
linear-regression/
│── linear_regression.py
│── README.md
```

---

## How to Run

Clone the repository:

```bash
git clone https://github.com/avidubey08/Linear-Regression-From-Scratch.git
```

Move into the project directory:

```bash
cd linear-regression
```

Run the file:

```bash
python linear_regression.py
```

---

## What I Learned

Through this project, I gained a deeper understanding of:

- How Linear Regression works mathematically
- Gradient Descent optimization
- Cost functions and error minimization
- Matrix operations using NumPy
- Model evaluation using MSE and R² score
- The importance of learning rate in convergence

This project was built to strengthen my understanding of machine learning fundamentals before using high-level libraries.