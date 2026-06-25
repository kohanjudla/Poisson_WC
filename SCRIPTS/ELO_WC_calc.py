
import pandas as pd
import numpy as np
import os

Start_rating = 1500
K = 20 #Subject to change
df = pd.read_csv("B:/results.csv")
df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop = True) # Chronologically order

ratings = {}

def get_rating(team):
    if team not in ratings:
        ratings[team] = Start_rating
    return ratings[team]

def expected_score(r_a, r_b):
    return 1 / (1+ 10** ((r_b - r_a)/400))

def update_elo(r_a, r_b, score_a):
    exp_a = expected_score(r_a, r_b)
    return r_a + K * (score_a - exp_a)

elo_home_list = []
elo_away_list = []

for _, row in df.iterrows():
    home = row["home_team"]
    away = row["away_team"]

    r_home = get_rating(home)
    r_away = get_rating(away)

    # store pre-match ratings
    elo_home_list.append(r_home)
    elo_away_list.append(r_away)

    # match result to score
    if row["home_score"] > row["away_score"]:
        score_home = 1
    elif row["home_score"] < row["away_score"]:
        score_home = 0
    else:
        score_home = 0.5

    # update ratings
    ratings[home] = update_elo(r_home, r_away, score_home)
    ratings[away] = update_elo(r_away, r_home, 1 - score_home)


# ADD TO DATAFRAME
df["elo_home"] = elo_home_list
df["elo_away"] = elo_away_list
df["elo_diff"] = df["elo_home"] - df["elo_away"]

#print(df.head())

# create folder if it doesn't exist
output_dir = r"B:\elo augmentation"
os.makedirs(output_dir, exist_ok=True)

# save file inside it
output_file = os.path.join(output_dir, f"results_elo_K{K}.csv")
df.to_csv(output_file, index=False)

print("Saved to:", output_file)