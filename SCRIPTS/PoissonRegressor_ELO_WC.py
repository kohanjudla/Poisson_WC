import pandas as pd
from sklearn.linear_model import PoissonRegressor
import joblib

df = pd.read_csv(r"B:\elo augmentation\results_elo_K20.csv")

X = df[["elo_home", "elo_away", "elo_diff", "neutral"]]
y_home = df["home_score"]
y_away = df["away_score"]

split = int(len(df) * 0.8)

X_train, X_test = X[:split], X[split:]
y_home_train, y_home_test = y_home[:split], y_home[split:]
y_away_train, y_away_test = y_away[:split], y_away[split:]

home_model = PoissonRegressor(alpha=0.1, max_iter=1000)
away_model = PoissonRegressor(alpha=0.1, max_iter=1000)

home_model.fit(X_train, y_home_train)
away_model.fit(X_train, y_away_train)

joblib.dump(home_model, "home_model.pkl")
joblib.dump(away_model, "away_model.pkl")

print("Models trained and saved")