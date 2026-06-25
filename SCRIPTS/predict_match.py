import numpy as np
import joblib
from scipy.stats import poisson

home_model = joblib.load("home_model.pkl")
away_model = joblib.load("away_model.pkl")

def score_matrix(lh, la, max_goals=5):
    m = np.zeros((max_goals+1, max_goals+1))
    for i in range(max_goals+1):
        for j in range(max_goals+1):
            m[i, j] = poisson.pmf(i, lh) * poisson.pmf(j, la)
    return m

def best_score(m):
    return np.unravel_index(np.argmax(m), m.shape)

# example input match features
X_new = np.array([[1600, 1500, 100, 1]])

lh = home_model.predict(X_new)[0]
la = away_model.predict(X_new)[0]

mat = score_matrix(lh, la)

print("Most likely score:", best_score(mat))