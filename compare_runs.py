import pandas as pd
from src.evaluate import corrected_paired_test

runs = pd.read_csv("results/runs.csv")
runs = runs[~runs["tuned"]]
cols = [f"fold_{i}" for i in range(1, 6)]


def last(imputer="median", anomaly="none"):
    r = runs[(runs["imputer"] == imputer) & (runs["anomaly"] == anomaly)].iloc[-1]
    return r[cols].astype(float)


base = last()
for imputer in ["knn", "iterative", "random_forest"]:
    print("imputer", imputer, corrected_paired_test(last(imputer=imputer), base, 1 / 4))
for anomaly in ["isolation_forest", "lof"]:
    print("anomaly", anomaly, corrected_paired_test(last(anomaly=anomaly), base, 1 / 4))