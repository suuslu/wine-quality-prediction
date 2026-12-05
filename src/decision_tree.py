from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "results" / "figures" / "decision_tree"
TABLES = ROOT / "results" / "tables" / "decision_tree"
SEED = 42

PARAM_GRID = {
    "tree__criterion": ["gini", "entropy"],
    "tree__max_depth": [3, 5, 10, None],
    "tree__min_samples_leaf": [1, 5, 10],
}


def run_experiment(wine_type):
    path = ROOT / "data" / f"winequality-{wine_type}.csv"
    data = pd.read_csv(path, sep=";").drop_duplicates()

    X = data.drop(columns="quality")
    y = data["quality"]
    labels = sorted(y.unique())

    # İki model aynı eğitim ve test örneklerini kullanır.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    # Nadir kalite sınıflarında her doğrulama katına örnek düşebilmesi için.
    n_splits = min(5, int(y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    results = []
    for feature_set, selector in [
        ("all", "passthrough"),
        ("selected", SelectKBest(score_func=f_classif, k=5)),
    ]:
        model = Pipeline([
            ("selection", selector),
            ("tree", DecisionTreeClassifier(random_state=SEED)),
        ])

        # Pipeline, özellik seçimini her katın yalnızca eğitim kısmında yapar.
        search = GridSearchCV(model, PARAM_GRID, scoring="f1_macro", cv=cv)
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        predictions = best_model.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, labels=labels, average="macro", zero_division=0
        )

        if feature_set == "selected":
            mask = best_model.named_steps["selection"].get_support()
            features = X.columns[mask].tolist()
        else:
            features = X.columns.tolist()

        tree = best_model.named_steps["tree"]
        results.append({
            "wine": wine_type,
            "feature_set": feature_set,
            "features": ", ".join(features),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "cv_folds": n_splits,
            "cv_macro_f1": search.best_score_,
            "test_accuracy": accuracy_score(y_test, predictions),
            "test_macro_precision": precision,
            "test_macro_recall": recall,
            "test_macro_f1": f1,
            "tree_depth": tree.get_depth(),
            **search.best_params_,
        })

        filename = f"decision_tree_{wine_type}_{feature_set}"

        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions, labels=labels, cmap="Blues", ax=ax
        )
        ax.set_title(f"{wine_type.title()} wine — {feature_set} features")
        fig.savefig(FIGURES / f"{filename}_confusion.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(18, 9))
        plot_tree(
            tree,
            feature_names=features,
            class_names=[str(label) for label in tree.classes_],
            max_depth=2,
            filled=True,
            rounded=True,
            ax=ax,
        )
        ax.set_title(f"{wine_type.title()} wine — {feature_set} features (top levels)")
        fig.savefig(FIGURES / f"{filename}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    return results


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame(run_experiment("red") + run_experiment("white"))
    results.to_csv(TABLES / "decision_tree_results.csv", index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()