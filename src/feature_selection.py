"""Leakage-safe feature selection for Wine Quality classification.
Run from repository root: python src/feature_selection.py --k 5
Matches supplied Decision Tree and Random Forest split and ANOVA selection.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def make_selector(k=5, random_state=RANDOM_STATE):
    """Unfitted selector for use inside each model's sklearn Pipeline."""
    return SelectKBest(score_func=f_classif, k=k)


def analyze_features(X_train, y_train, k=5, random_state=RANDOM_STATE):
    """Fit rankings exclusively on training data; return selector and table."""
    if not 1 <= k <= X_train.shape[1]:
        raise ValueError('k must be between 1 and the number of features')
    if 'quality' in X_train.columns:
        raise ValueError('Target quality must not be included in features')
    y = pd.Series(y_train.to_numpy() if hasattr(y_train, 'to_numpy') else y_train,
                  index=X_train.index)
    selector = make_selector(k, random_state).fit(X_train, y)
    forest = RandomForestClassifier(n_estimators=200, random_state=random_state,
                                    n_jobs=-1).fit(X_train, y)
    table = pd.DataFrame({
        'feature': X_train.columns,
        'pearson_correlation': X_train.corrwith(y).to_numpy(),
        'mutual_information': mutual_info_classif(X_train, y, random_state=random_state),
        'anova_f_score': selector.scores_,
        'anova_p_value': selector.pvalues_,
        'random_forest_importance': forest.feature_importances_,
        'selected': selector.get_support(),
    })
    table['absolute_pearson'] = table['pearson_correlation'].abs()
    return selector, table.sort_values('anova_f_score', ascending=False)


def save_results(table, wine_type, output_dir):
    output_dir = Path(output_dir)
    figures = output_dir / 'figures' / 'feature_selection'
    tables = output_dir / 'tables' / 'feature_selection'
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables / f'{wine_type}_feature_scores.csv', index=False)
    table.loc[table.selected, ['feature']].to_csv(
        tables / f'{wine_type}_selected_features.csv', index=False)
    for column, label in [('absolute_pearson', 'Absolute Pearson correlation'),
                          ('mutual_information', 'Mutual information'),
                          ('anova_f_score', 'ANOVA F-score'),
                          ('random_forest_importance', 'Random forest importance')]:
        ranked = table.sort_values(column)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(ranked.feature, ranked[column],
                color=['#28786f' if s else '#a0a0a0' for s in ranked.selected])
        ax.set_xlabel(label)
        ax.set_title(f'{wine_type.title()} wine – {label}\nGreen = selected by ANOVA F-test')
        fig.tight_layout()
        fig.savefig(figures / f'{wine_type}_{column}.png', dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=RANDOM_STATE)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    for wine in ('red', 'white'):
        df = pd.read_csv(args.root / 'data' / f'winequality-{wine}.csv', sep=';')
        raw_rows = len(df)
        df = df.drop_duplicates()
        X, y = df.drop(columns='quality'), df['quality']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.seed, stratify=y)
        _, table = analyze_features(X_train, y_train, args.k, args.seed)
        save_results(table, wine, args.root / 'results')
        print(f'\n{wine.upper()} | raw: {raw_rows} | duplicates removed: {raw_rows-len(df)} | train: {len(X_train)} | test: {len(X_test)}')
        print(table.to_string(index=False))
        print('Selected:', table.loc[table.selected, 'feature'].tolist())


if __name__ == '__main__':
    main()
