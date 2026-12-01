import sys

import numpy as np
import yaml
from sklearn.ensemble import IsolationForest

from src.data import load_data
from src.preprocessing import (clean_dataset, drop_duplicate_rows, split_features_target,
                               split_dev_test, build_preprocessor)

config = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "config.yaml"))
df = drop_duplicate_rows(clean_dataset(load_data(config["data"]["path"]), config["diagnostics"]),
                         config["diagnostics"].get("id_column"))
X, y, extras = split_features_target(df, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
X_dev, _, y_dev, _, _, _ = split_dev_test(X, y, extras, config["test_set"]["size"], config["test_set"]["random_state"])

Z = build_preprocessor(config["preprocessing"]).fit_transform(X_dev, y_dev)
score = -IsolationForest(random_state=42).fit(Z).score_samples(Z)
top = score >= np.quantile(score, 0.95)
print(f"reincidem: top 5% = {y_dev.values[top].mean():.3f}  ·  restantes = {y_dev.values[~top].mean():.3f}")