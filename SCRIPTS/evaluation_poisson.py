import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, log_loss
import joblib
from scipy.stats import poisson

df = pd.read_csv(r"B:\elo augmentation\results_elo_K20.csv")

X = df[["elo_home", "elo_away", "elo_diff", "neutral"]]

def log_loss_poisson(y_true, lam):
    return -np.mean(poisson.logpmf(y_true, lam))

y_home = df["home_score"].values
y_away = df["away_score"].values

home_model = joblib.load("home_model.pkl")
away_model = joblib.load("away_model.pkl")

lambda_home = home_model.predict(X)
lambda_away = away_model.predict(X)

mae_home = mean_absolute_error(y_home, lambda_home)
mae_away = mean_absolute_error(y_away, lambda_away)

print("MAE home goals:", mae_home)
print("MAE away goals:", mae_away)

ll_home = log_loss_poisson(y_home, lambda_home)
ll_away = log_loss_poisson(y_away, lambda_away)

print("Log loss home:", ll_home)
print("Log loss away:", ll_away)

total_logloss = ll_home + ll_away
print("Total log loss:", total_logloss)