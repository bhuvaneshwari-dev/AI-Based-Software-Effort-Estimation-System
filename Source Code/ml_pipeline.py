"""One feature pipeline for training, web estimates and what-if scenarios."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

DATA = Path(__file__).with_name("Dataset Software Effort.csv")
CATEGORIES = {
    "App Type": ["AI/ML Platform", "Cloud SaaS", "E-commerce", "FinTech", "Internal Tool", "Mobile App"],
    "Team Experience": ["Expert", "Intermediate", "Junior", "Mixed"],
    "Technology": ["Go/Angular", "Java/Spring", "Node.js/React", "PHP/Laravel", "Python/Django", "Ruby on Rails"],
    "Complexity": ["High", "Low", "Medium", "Very High"],
}
FIELDS = ["Project Size", *CATEGORIES]
# Class IDs are positions in these ordered lists, never alphabetical label codes.
BANDS = {
    "Estimated Time (Mo)": ([20, 40, 60], ["Short (<=20 mo)", "Medium (>20-40 mo)",
                                           "Long (>40-60 mo)", "Very Long (>60 mo)"]),
    "Manpower": ([11], ["Low (2-11 members)", "High (12-20 members)"]),
    "Estimated Cost": ([500000, 1500000, 3000000], ["Low (<=Rs5L)", "Medium (>Rs5-15L)",
                                                  "High (>Rs15-30L)", "Very High (>Rs30L)"]),
}


def validate(values):
    if not 50 <= values[0] <= 999:
        raise ValueError("Project size must be between 50 and 999.")
    for field, value in zip(CATEGORIES, values[1:], strict=True):
        if value not in CATEGORIES[field]:
            raise ValueError(f"Invalid {field}.")


def load_data():
    frame = pd.read_csv(DATA).drop_duplicates().dropna(subset=FIELDS + list(BANDS))
    return frame.reset_index(drop=True)


class MLPredictor:
    def __init__(self, frame=None):
        if frame is None:
            frame = load_data()
        self.encoder = OneHotEncoder(categories=list(CATEGORIES.values()), sparse_output=False)
        self.encoder.fit(frame[list(CATEGORIES)])
        features = self.transform(frame)
        self.models = {}
        for target, (limits, labels) in BANDS.items():
            y = np.digitize(frame[target], limits, right=True)
            models = {
                "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
                "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=.08,
                                         random_state=42, n_jobs=2),
            }
            for model in models.values():
                model.fit(features, y)
            self.models[target] = models

    def transform(self, frame):
        # Never include cost, time, staffing or derivatives of these outputs.
        return np.column_stack((frame["Project Size"], self.encoder.transform(frame[list(CATEGORIES)])))

    def predict(self, project_size, app_type, team_experience, technology, complexity):
        values = [project_size, app_type, team_experience, technology, complexity]
        validate(values)
        x = self.transform(pd.DataFrame([values], columns=FIELDS))
        results = {}
        for target, models in self.models.items():
            labels = BANDS[target][1]
            results[target] = {name: labels[int(model.predict(x)[0])] for name, model in models.items()}
        return results


def evaluate():
    train, test = train_test_split(load_data(), test_size=.2, random_state=42)
    predictor = MLPredictor(train)
    x = predictor.transform(test)
    print(f"Train {len(train)} | Test {len(test)} | weighted precision, recall and F1")
    for target, models in predictor.models.items():
        y = np.digitize(test[target], BANDS[target][0], right=True)
        for name, model in models.items():
            predicted = model.predict(x)
            scores = [accuracy_score(y, predicted)]
            for metric in (precision_score, recall_score, f1_score):
                scores.append(metric(y, predicted, average="weighted", zero_division=0))
            print(target, name, *(f"{score:.2%}" for score in scores))
