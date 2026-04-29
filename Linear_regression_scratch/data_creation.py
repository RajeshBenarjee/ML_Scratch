import numpy as np
import pandas as pd

np.random.seed(42)

x = np.linspace(0, 100, 100)

noise = np.random.normal(0, 5, size=100)

y = 3 * x + 7 + noise


df = pd.DataFrame({'x': x, 'y': y})

df.to_csv('linear_regression_data.csv', index=False)

print("Dataset created and saved to 'linear_regression_data.csv'")
