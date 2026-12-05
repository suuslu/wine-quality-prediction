"""Random Forest experiments; run from any directory with --help for options.

Matches the supplied Decision Tree methodology: exact deduplication,
80/20 stratified split, and ANOVA top-five selection inside cross-validation.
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
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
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


def train_random_forest(X_train, y_train, *, feature_set="all", seed=42, tune=True, jobs=1):
    """Fit selection inside each CV training fold; never use test data for tuning."""
    if feature_set not in ("all", "selected"):
        raise ValueError("feature_set must be all or selected")
    selector = "passthrough" if feature_set == "all" else SelectKBest(f_classif, k=5)
    model = Pipeline([
        ("selection", selector),
        ("forest", RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=jobs)),
    ])
    if not tune:
        return model.fit(X_train, y_train), None
    folds = min(5, int(pd.Series(y_train).value_counts().min()))
    if folds < 2:
        raise ValueError("Parameter search requires at least two training rows per class.")
    search = GridSearchCV(
        model,
        {"forest__max_depth": [None, 12], "forest__min_samples_leaf": [1, 2],
         "forest__class_weight": [None, "balanced"]},
        scoring="f1_macro", cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        n_jobs=1, error_score="raise", return_train_score=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, pd.DataFrame(search.cv_results_)


def selected_feature_names(model, columns):
    selector = model.named_steps["selection"]
    return list(columns) if isinstance(selector, str) else list(columns[selector.get_support()])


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
    importance = pd.Series(
        model.named_steps["forest"].feature_importances_,
        index=selected_feature_names(model, X_test.columns),
    ).sort_values()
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
    # Separate run folders prevent preliminary and final settings being mixed.
    tables = args.output_dir / "tables" / "random_forest" / args.run_name
    figures = args.output_dir / "figures" / "random_forest" / args.run_name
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
        raw_rows = len(data)
        duplicate_rows = int(data.duplicated().sum())
        # Keep original row indices, exactly as in the supplied Decision Tree code.
        data = data.drop_duplicates()
        X, y = data.drop(columns="quality"), data["quality"]
        if not (y == y.astype(int)).all():
            raise ValueError("Quality scores must be integers.")
        labels = sorted(y.unique().tolist())
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.seed, stratify=y,
        )
        # Export indices so teammates can reproduce precisely the same partition.
        split = pd.DataFrame({"source_row": data.index, "partition": "train"}, index=data.index)
        split.loc[X_test.index, "partition"] = "test"
        split.to_csv(tables / f"random_forest_{color}_split.csv", index=False)
        overlap = len(set(map(tuple, X_train.to_numpy())) & set(map(tuple, X_test.to_numpy())))
        metadata[color] = {
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "raw_rows": raw_rows, "shape_after_deduplication": list(data.shape),
            "duplicate_rows_removed": duplicate_rows,
            "cv_folds": min(5, int(y_train.value_counts().min())),
            "feature_vectors_in_both_partitions": overlap,
            "train_class_counts": y_train.value_counts().sort_index().to_dict(),
            "test_class_counts": y_test.value_counts().sort_index().to_dict(),
        }
        metadata[color]["variants"] = {}
        for variant in ("all", "selected"):
            print(f"Training {color}/{variant} features...", flush=True)
            model, cv = train_random_forest(
                X_train, y_train, feature_set=variant, seed=args.seed, tune=args.tune, jobs=args.jobs,
            )
            features = selected_feature_names(model, X.columns)
            metrics, report, predicted = evaluate_random_forest(model, X_test, y_test, labels)
            prefix = f"random_forest_{color}_{variant}"
            save_outputs(model, X_test, y_test, predicted, labels, report, prefix, tables, figures)
            if cv is not None:
                cv.to_csv(tables / f"{prefix}_cv.csv", index=False)
            rows.append({"dataset": color, "features": variant, "n_features": len(features),
                         "train_rows": len(X_train), "test_rows": len(X_test),
                         "cv_folds": metadata[color]["cv_folds"],
                         "selected_features": ", ".join(features),
                         "cv_macro_f1": None if cv is None else float(cv["mean_test_score"].max()),
                         **metrics})
            metadata[color]["variants"][variant] = {
                "features": features, "parameters": model.named_steps["forest"].get_params(),
                "best_cv_macro_f1": None if cv is None else float(cv["mean_test_score"].max()),
            }
    summary = pd.DataFrame(rows)
    summary.to_csv(tables / "random_forest_metrics.csv", index=False)
    manifest = {"status": "aligned_with_supplied_decision_tree_code",
                "drop_exact_duplicates": True, "feature_selection": "ANOVA F-test, k=5, inside CV pipeline", "seed": args.seed,
                "test_size": args.test_size, "target": "original_quality_multiclass",
                "stratify": True, "tuning": args.tune,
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
    parser.add_argument("--run-name", default="random_forest_aligned")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-tune", dest="tune", action="store_false",
                        help="Skip tuning for a quick check; default is training-only CV search")
    parser.set_defaults(tune=True)
    run(parser.parse_args())
