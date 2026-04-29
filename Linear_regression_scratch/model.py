import numpy as np

class LinearRegressionScratch:
    def __init__(self, learning_rate=0.0001, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.m = 0
        self.b = 0

    def loss_function(self, X, y):
        n = len(X)
        y_pred = self.m * X + self.b
        return ((y - y_pred) ** 2).mean() # mean square error

    def fit(self, X, y):
        n = len(X)

        for i in range(self.epochs):
            y_pred = self.m * X + self.b

            m_gradient = -(2/n) * np.sum(X * (y - y_pred))
            b_gradient = -(2/n) * np.sum(y - y_pred)

            self.m -= self.learning_rate * m_gradient
            self.b -= self.learning_rate * b_gradient

    def predict(self, X):
        return self.m * X + self.b