"""A reproducible planning exercise. All outcomes are simulated."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from ml_pipeline import BANDS, CATEGORIES, FIELDS, MLPredictor


def simulate(count=12000, seed=731):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({"Project Size": rng.integers(50, 1000, count)})
    for field, options in CATEGORIES.items():
        data[field] = rng.choice(options, count)
    data = data.drop_duplicates().reset_index(drop=True)
    n = len(data)
    # Illustrative assumptions only. No original CSV outcomes are used.
    size = data["Project Size"]
    complexity = data["Complexity"].map({"Low": .68, "Medium": .9, "High": 1.15, "Very High": 1.55})
    experience = data["Team Experience"].map({"Junior": 1.12, "Mixed": 1.04, "Intermediate": 1., "Expert": .9})
    scope = size * complexity * experience
    # More scope calls for more parallel work, with small random variations.
    team = (3 + .015 * scope + rng.normal(0, .45, n)).round().clip(2, 20)
    months = (3 + .055 * scope + rng.normal(0, 1, n)).clip(lower=1).round(1)
    # Simplified project pricing: setup fee + price per adjusted size unit.
    cost = 60000 + 2750 * scope * rng.uniform(.94, 1.06, n)
    data["Estimated Time (Mo)"] = months
    data["Manpower"] = team.astype(int)
    data["Estimated Cost"] = cost.round().astype(int)
    return data


@lru_cache(maxsize=1)
def benchmark():
    data = simulate()
    # Entire size values are reserved for testing, across all combinations.
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    train_ids, test_ids = next(split.split(data, groups=data["Project Size"]))
    train, test = data.iloc[train_ids], data.iloc[test_ids]
    predictor = MLPredictor(train)
    x = predictor.transform(test)
    metrics = []
    for target, models in predictor.models.items():
        limits, labels = BANDS[target]
        actual = np.digitize(test[target], limits, right=True)
        counts = np.bincount(actual, minlength=len(labels))
        for name, model in models.items():
            predicted = model.predict(x)
            metrics.append(dict(target=target, model=name, accuracy=accuracy_score(actual, predicted),
                                balanced=balanced_accuracy_score(actual, predicted),
                                macro_f1=f1_score(actual, predicted, average="macro"),
                                counts=counts.tolist()))
    return predictor, metrics, len(train), len(test)


if __name__ == "__main__":
    from pathlib import Path
    directory = Path(__file__).parent / "instance"
    directory.mkdir(exist_ok=True)
    simulate().to_csv(directory / "synthetic_projects.csv", index=False)
    _, results, training, testing = benchmark()
    print(f"SYNTHETIC ONLY | training {training} | testing {testing}")
    for row in results:
        print("{target} | {model} | accuracy {accuracy:.2%} | balanced {balanced:.2%} | macro F1 {macro_f1:.2%} | counts {counts}".format(**row))
