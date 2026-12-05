"""KNN experiments for Section 6.7 of the wine quality project.

Run from the repository root: ``python src/knn.py``.
The experiment follows the report's shared setup: exact duplicates are removed,
red and white wines are modeled separately, and a stratified 80/20 split with
random_state=42 is used. Feature selection, scaling, and tuning stay inside CV folds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "red": ROOT / "data" / "winequality-red.csv",
    "white": ROOT / "data" / "winequality-white.csv",
}
TABLES_DIR = ROOT / "results" / "tables" / "knn"
FIGURES_DIR = ROOT / "results" / "figures" / "knn"
RANDOM_STATE = 42
TEST_SIZE = 0.20
SELECTED_FEATURE_COUNT = 5
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 19, 25]
DISTANCE_METRICS = ["euclidean", "manhattan"]


def build_pipeline(use_scaling: bool, use_selection: bool) -> Pipeline:
    """Create preprocessing steps followed by the KNN classifier."""
    steps = []
    if use_selection:
        steps.append(
            ("feature_selection", SelectKBest(score_func=f_classif, k=SELECTED_FEATURE_COUNT))
        )
    if use_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("knn", KNeighborsClassifier()))
    return Pipeline(steps)


def plot_tuning(dataset_name: str, tuning: pd.DataFrame) -> None:
    """Plot cross-validation Macro F1 over K for each feature/scaling setup."""
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for row, feature_set in enumerate(["all", "selected"]):
        for col, scaling in enumerate(["unscaled", "scaled"]):
            axis = axes[row, col]
            subset = tuning[
                (tuning["feature_set"] == feature_set)
                & (tuning["scaling"] == scaling)
            ]
            for metric in DISTANCE_METRICS:
                curve = subset[subset["distance_metric"] == metric].sort_values("k")
                axis.plot(
                    curve["k"],
                    curve["cv_macro_f1"],
                    marker="o",
                    label=metric.title(),
                )
            axis.set_title(f"{feature_set.title()} features, {scaling}")
            axis.set_xlabel("Number of neighbors (K)")
            axis.set_ylabel("Cross-validation Macro F1")
            axis.grid(alpha=0.25)
            axis.legend(title="Distance")

    figure.suptitle(f"{dataset_name.title()} wine: KNN parameter selection", fontsize=15)
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / f"knn_{dataset_name}_k_tuning.png", dpi=300, bbox_inches="tight"
    )
    plt.close(figure)


def evaluate_dataset(dataset_name: str, csv_path: Path):
    data = pd.read_csv(csv_path, sep=";").drop_duplicates()
    X = data.drop(columns="quality")
    y = data["quality"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Match the project's model protocol: five folds for red, four for white
    # when the rarest training class has only four members.
    fold_count = min(5, int(y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=RANDOM_STATE)
    variants = [
        ("all", False, False),
        ("all", True, False),
        ("selected", False, True),
        ("selected", True, True),
    ]
    result_rows = []
    tuning_frames = []
    matrices = {}

    for feature_set, use_scaling, use_selection in variants:
        scaling_name = "scaled" if use_scaling else "unscaled"
        search = GridSearchCV(
            estimator=build_pipeline(use_scaling, use_selection),
            param_grid={
                "knn__n_neighbors": K_VALUES,
                "knn__metric": DISTANCE_METRICS,
            },
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        predictions = search.predict(X_test)
        model = search.best_estimator_

        if use_selection:
            selector = model.named_steps["feature_selection"]
            feature_names = X.columns[selector.get_support()].tolist()
        else:
            feature_names = X.columns.tolist()

        result_rows.append(
            {
                "dataset": dataset_name,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "feature_set": feature_set,
                "scaling": scaling_name,
                "features": ", ".join(feature_names),
                "best_k": search.best_params_["knn__n_neighbors"],
                "distance_metric": search.best_params_["knn__metric"],
                "cv_macro_f1": search.best_score_,
                "test_accuracy": accuracy_score(y_test, predictions),
                "test_precision_macro": precision_score(
                    y_test, predictions,
                    labels=sorted(y.unique()),
                    average="macro",
                    zero_division=0,
                ),
                "test_recall_macro": recall_score(
                    y_test, predictions,
                    labels=sorted(y.unique()),
                    average="macro",
                    zero_division=0,
                ),
                "test_macro_f1": f1_score(
                    y_test, predictions,
                    labels=sorted(y.unique()),
                    average="macro",
                    zero_division=0,
                ),
            }
        )
        matrices[(feature_set, scaling_name)] = confusion_matrix(
            y_test, predictions, labels=sorted(y.unique())
        )

        cv_results = pd.DataFrame(search.cv_results_)
        cv_results = cv_results[
            ["param_knn__n_neighbors", "param_knn__metric", "mean_test_score", "std_test_score"]
        ].rename(
            columns={
                "param_knn__n_neighbors": "k",
                "param_knn__metric": "distance_metric",
                "mean_test_score": "cv_macro_f1",
                "std_test_score": "cv_macro_f1_std",
            }
        )
        cv_results["feature_set"] = feature_set
        cv_results["scaling"] = scaling_name
        tuning_frames.append(cv_results)

    result_frame = pd.DataFrame(result_rows)
    tuning_frame = pd.concat(tuning_frames, ignore_index=True)
    plot_tuning(dataset_name, tuning_frame)

    # One figure per wine type keeps the four confusion matrices comparable.
    labels = sorted(y.unique())
    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    for axis, (feature_set, scaling_name), matrix in zip(
        axes.flat, matrices.keys(), matrices.values()
    ):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=axis,
        )
        axis.set_title(f"{feature_set.title()} features, {scaling_name}")
        axis.set_xlabel("Predicted quality")
        axis.set_ylabel("Actual quality")
    figure.suptitle(f"{dataset_name.title()} wine: KNN confusion matrices", fontsize=15)
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / f"knn_{dataset_name}_confusion_matrices.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)
    return result_frame, tuning_frame


def plot_metric_comparison(results: pd.DataFrame) -> None:
    """Compare test Accuracy and Macro F1 for the four final configurations."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, metric, title in zip(
        axes,
        ["test_accuracy", "test_macro_f1"],
        ["Test Accuracy", "Test Macro F1"],
    ):
        chart_data = results.copy()
        chart_data["configuration"] = (
            chart_data["feature_set"].str.title() + " / " + chart_data["scaling"]
        )
        sns.barplot(
            data=chart_data,
            x="dataset",
            y=metric,
            hue="configuration",
            errorbar=None,
            ax=axis,
        )
        axis.set_title(title)
        axis.set_xlabel("Wine type")
        axis.set_ylabel("Score")
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("KNN test performance by feature set and scaling", fontsize=15)
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "knn_test_performance_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    result_frames = []
    tuning_frames = []

    for dataset_name, csv_path in DATASETS.items():
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")
        result_frame, tuning_frame = evaluate_dataset(dataset_name, csv_path)
        result_frames.append(result_frame)
        tuning_frames.append(tuning_frame.assign(dataset=dataset_name))

    results = pd.concat(result_frames, ignore_index=True)
    tuning = pd.concat(tuning_frames, ignore_index=True)
    results.to_csv(TABLES_DIR / "knn_results.csv", index=False)
    tuning.to_csv(TABLES_DIR / "knn_cv_tuning.csv", index=False)
    plot_metric_comparison(results)

    print("KNN test results:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nTables saved in {TABLES_DIR}")
    print(f"Graphs saved in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
