"""Evaluate on a holdout, then optionally use the same predictor as Flask."""
import argparse
from ml_pipeline import CATEGORIES, MLPredictor, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true", help="Print holdout metrics and exit")
    args = parser.parse_args()
    evaluate()
    if args.evaluate:
        return
    size = int(input("Project size (50-999): "))
    values = []
    for field, choices in CATEGORIES.items():
        print(field, *[f"{i}. {value}" for i, value in enumerate(choices, 1)], sep="\n")
        index = int(input("Choice: "))
        if not 1 <= index <= len(choices):
            raise ValueError("Choose a listed option.")
        values.append(choices[index - 1])
    for target, results in MLPredictor().predict(size, *values).items():
        print(target, results)


if __name__ == "__main__":
    main()
