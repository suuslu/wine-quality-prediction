"""Random Forest experiments; run from any directory with --help for options.

The default split is provisional until the team agrees on preprocessing.
Feature selection belongs to the teammate: pass their training-only feature list.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]


def train_random_forest(X_train, y_train, *, seed=42, tune=False, jobs=1):
    """Accept the team's preprocessed training data without resplitting it.

    Return the fitted estimator and optional cross-validation results.
    Test data must never be supplied to this function for parameter selection.
    """
    model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=jobs)
    if not tune:
        return model.fit(X_train, y_train), None
    folds = min(3, int(pd.Series(y_train).value_counts().min()))
    if folds < 2:
        raise ValueError("Parameter search requires at least two training rows per class.")
    search = GridSearchCV(
        model,
        {"max_depth": [None, 12], "min_samples_leaf": [1, 2],
         "class_weight": [None, "balanced"]},
        scoring="f1_macro", cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        n_jobs=1, error_score="raise", return_train_score=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, pd.DataFrame(search.cv_results_)


def evaluate_random_forest(model, X_test, y_test, labels):
    """Use explicit labels and macro averaging, including unpredicted classes."""
    predicted = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predicted, labels=labels, average="macro", zero_division=0,
    )
    metrics = {"accuracy": accuracy_score(y_test, predicted),
               "precision_macro": precision, "recall_macro": recall, "f1_macro": f1}
    report = pd.DataFrame(classification_report(
        y_test, predicted, labels=labels, output_dict=True, zero_division=0,
    )).T
    return metrics, report, predicted


def save_outputs(model, X_test, y_test, predicted, labels, report, prefix, tables, figures):
    report.to_csv(tables / f"{prefix}_classification_report.csv", index_label="class")
    pd.DataFrame({"source_row": X_test.index, "actual": np.asarray(y_test),
                  "predicted": predicted}).to_csv(tables / f"{prefix}_predictions.csv", index=False)
    matrix = confusion_matrix(y_test, predicted, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        tables / f"{prefix}_confusion_matrix.csv", index_label="actual / predicted")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(prefix.replace("_", " "))
    fig.tight_layout()
    fig.savefig(figures / f"{prefix}_confusion_matrix.png", dpi=160)
    plt.close(fig)
    importance = pd.Series(model.feature_importances_, index=X_test.columns).sort_values()
    importance.rename("impurity_importance").to_csv(
        tables / f"{prefix}_feature_importance.csv", index_label="feature")
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.plot.barh(ax=ax, color="#287d8e")
    ax.set(xlabel="Mean decrease in impurity", title=prefix.replace("_", " "))
    fig.tight_layout()
    fig.savefig(figures / f"{prefix}_feature_importance.png", dpi=160)
    plt.close(fig)


def run(args):
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    selected = None
    if args.selected_features:
        selected = json.loads(args.selected_features.read_text(encoding="utf-8-sig"))
        if (not isinstance(selected, dict) or not selected or
                set(selected) - {"red", "white"}):
            raise ValueError('Feature JSON must map "red" and/or "white" to feature lists.')
        for color, names in selected.items():
            if (not isinstance(names, list) or not names or
                    not all(isinstance(n, str) for n in names) or
                    len(names) != len(set(names)) or set(names) - set(FEATURES) or
                    len(names) >= len(FEATURES)):
                raise ValueError(f"{color}: provide unique, valid names for a proper feature subset.")

    # Separate run folders prevent preliminary and final settings being mixed.
    tables = args.output_dir / "tables" / args.run_name
    figures = args.output_dir / "figures" / args.run_name
    for folder in [tables, figures]:
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"Output already contains files: {folder}. Choose a new --run-name.")
    for folder in [tables, figures]:
        folder.mkdir(parents=True, exist_ok=True)
    rows, metadata = [], {}
    for color in ("red", "white"):
        source = args.data_dir / f"winequality-{color}.csv"
        data = pd.read_csv(source, sep=";")
        if set(data.columns) != set(FEATURES + ["quality"]):
            raise ValueError(f"Unexpected dataset columns: {source}")
        if data.isna().any().any() or not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError("Missing/nonfinite values: use the team's agreed preprocessing first.")
        X, y = data[FEATURES], data["quality"]
        if not (y == y.astype(int)).all():
            raise ValueError("Quality scores must be integers.")
        labels = sorted(y.unique().tolist())
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.seed, stratify=y,
        )
        # Export indices so teammates can reproduce precisely the same partition.
        split = pd.DataFrame({"source_row": data.index, "partition": "train"})
        split.loc[X_test.index, "partition"] = "test"
        split.to_csv(tables / f"random_forest_{color}_split.csv", index=False)
        overlap = len(set(map(tuple, X_train.to_numpy())) & set(map(tuple, X_test.to_numpy())))
        metadata[color] = {
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "shape": list(data.shape), "duplicate_rows": int(data.duplicated().sum()),
            "feature_vectors_in_both_partitions": overlap,
            "train_class_counts": y_train.value_counts().sort_index().to_dict(),
            "test_class_counts": y_test.value_counts().sort_index().to_dict(),
        }
        variants = {"all": FEATURES}
        if selected and color in selected:
            variants["selected"] = selected[color]
        metadata[color]["variants"] = {}
        for variant, features in variants.items():
            print(f"Training {color}/{variant} ({len(features)} features)...", flush=True)
            model, cv = train_random_forest(
                X_train[features], y_train, seed=args.seed, tune=args.tune, jobs=args.jobs,
            )
            metrics, report, predicted = evaluate_random_forest(model, X_test[features], y_test, labels)
            prefix = f"random_forest_{color}_{variant}"
            save_outputs(model, X_test[features], y_test, predicted, labels, report, prefix, tables, figures)
            if cv is not None:
                cv.to_csv(tables / f"{prefix}_cv.csv", index=False)
            rows.append({"dataset": color, "features": variant, "n_features": len(features),
                         "train_rows": len(X_train), "test_rows": len(X_test), **metrics})
            metadata[color]["variants"][variant] = {
                "features": features, "parameters": model.get_params(),
                "best_cv_macro_f1": None if cv is None else float(cv["mean_test_score"].max()),
            }
    summary = pd.DataFrame(rows)
    summary.to_csv(tables / "random_forest_metrics.csv", index=False)
    manifest = {"status": "provisional_team_methodology_pending", "seed": args.seed,
                "test_size": args.test_size, "target": "original_quality_multiclass",
                "stratify": True, "tuning": args.tune,
                "selected_feature_source": str(args.selected_features) if selected else None,
                "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                             "numpy": np.__version__, "sklearn": sklearn.__version__,
                             "matplotlib": matplotlib.__version__}, "datasets": metadata}
    (tables / "random_forest_run.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Tables: {tables}\nFigures: {figures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--run-name", default="random_forest_provisional")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--tune", action="store_true", help="Training-only stratified CV parameter search")
    parser.add_argument("--selected-features", type=Path, help="JSON with red/white feature-name arrays")
    run(parser.parse_args())
