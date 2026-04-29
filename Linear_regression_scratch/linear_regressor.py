import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv("linear_regression_data.csv")

# Loss function: Mean Squared Error
def loss_function(m, b, points):
    total_error = 0
    for i in range(len(points)):
        x = points.iloc[i].x
        y = points.iloc[i].y
        total_error += (y - (m * x + b)) ** 2
    return total_error / len(points)

# derivation step 
def gradient_descent(m_now, b_now, points, learning_rate):
    m_gradient = 0
    b_gradient = 0
    n = len(points)

    for i in range(n):
        x = points.iloc[i].x
        y = points.iloc[i].y
        m_gradient += -(2/n) * x * (y - (m_now * x + b_now))
        b_gradient += -(2/n) * (y - (m_now * x + b_now))

    m = m_now - m_gradient * learning_rate
    b = b_now - b_gradient * learning_rate
    return m, b

# Initial values
m = 0
b = 0
learning_rate = 0.0001
epochs = 1000

# Training
for i in range(epochs):
    m, b = gradient_descent(m, b, df, learning_rate)
    if i % 100 == 0:
        current_loss = loss_function(m, b, df)
        print(f"Epoch {i}: m = {m:.4f}, b = {b:.4f}, Loss = {current_loss:.4f}")

# Final values
print(f"\nFinal values: Slope (m) = {m:.4f}, Intercept (b) = {b:.4f}")
print(f"Final Loss: {loss_function(m, b, df):.4f}")

# Plotting the regression line
plt.figure(figsize=(10, 6))
plt.scatter(df.x, df.y, color='black')
x_vals = np.linspace(0, 100, 100)
y_vals = m * x_vals + b
plt.plot(x_vals, y_vals, color='red')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Linear Regression from Scratch')
plt.legend()
plt.grid(True)
plt.show()
