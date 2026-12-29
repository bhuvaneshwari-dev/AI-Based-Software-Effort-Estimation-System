"""Recheck the two difficult targets on the original CSV with grouped folds."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml_pipeline import BANDS, FIELDS, load_data


def audit():
    data = load_data()
    x = pd.get_dummies(data[FIELDS], dtype=float).to_numpy()
    groups = data.groupby(FIELDS).ngroup()
    candidates = {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.08,
                                 n_jobs=2, random_state=42),
        "Histogram boosting": HistGradientBoostingClassifier(max_leaf_nodes=7, max_iter=50),
    }
    for target in ("Manpower", "Estimated Cost"):
        y = np.digitize(data[target], BANDS[target][0], right=True)
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=123)
        splits = list(folds.split(x, y, groups))
        for name, model in candidates.items():
            scores = cross_val_score(model, x, y, cv=splits, scoring="accuracy")
            print(f"{target} | {name} | {scores.mean():.2%}")


if __name__ == "__main__":
    audit()
