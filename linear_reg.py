import numpy as np

#generate some random data for testing
np.random.seed(42)

X = np.random.rand(100,1)
y = 2 * X.flatten() + 1 + np.random.randn(100) * 0.1

y = y.reshape(-1,1)

#add bias term to X
X_b = np.c_[np.ones((100,1)), X]

#initialize theta with random values
theta = np.random.rand(2,1)

learning_rate = 0.1
iterations = 1000

def pred(X,theta):
    return np.dot(X,theta)

#task 2 use gradient descent to optimise the model
def grad(X,y,theta,learning_rate,iterations):
    m = len(y)

    for i in range(iterations):
        y_pred = pred(X,theta)

        d_theta = (1/m) * np.dot(X.T,(y_pred - y))

        theta -= learning_rate * d_theta

    return theta

#task 3 evaluation metrics
def mse(y_true,y_pred):
    return np.mean((y_true - y_pred) ** 2)

def r2_score(y_true,y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return 1 - (ss_res / ss_tot)

#gradient descent
theta_optimized = grad(X_b,y,theta,learning_rate,iterations)

#make predictions
y_pred = pred(X_b,theta_optimized)

mse_value = mse(y,y_pred)
r2 = r2_score(y,y_pred)

print("Optimized Theta:")
print(theta_optimized)

print("Mean Squared Error:",mse_value)
print("R2 Score:",r2)



# Optimized Theta:
#on alpha = 0.01(learning rate)
# [[1.2867741 ]
#  [1.42977016]]
# Mean Squared Error: 0.0324983517558521
# R2 Score: 0.9051413475008165

# Optimized Theta:
#alpha =0.1
# [[1.02195267]
#  [1.95314707]]
# Mean Squared Error: 0.008065913796107277
# R2 Score: 0.9764565994109061