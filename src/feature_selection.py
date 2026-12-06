"""Training-set ANOVA feature rankings for Section 6.4.
Run from repository root: python src/feature_selection.py --k 5
Uses the same deduplication, split and selection as Decision Tree, KNN and
Random Forest. These tables describe selection on the complete training set.
During model tuning, each model fits its own selector inside each CV fold;
the exported feature lists must not be used to preselect inputs before CV.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def make_selector(k=5):
    """Use the same selection rule as the three model pipelines."""
    return SelectKBest(score_func=f_classif, k=k)


def analyze_features(X_train, y_train, k=5):
    """Rank features by training-set ANOVA F-score; keep the top k."""
    if not 1 <= k <= X_train.shape[1]:
        raise ValueError('k must be between 1 and the number of features')
    if 'quality' in X_train.columns:
        raise ValueError('Target quality must not be included in features')
    selector = make_selector(k).fit(X_train, y_train)
    table = pd.DataFrame({
        'feature': X_train.columns,
        'anova_f_score': selector.scores_,
        'anova_p_value': selector.pvalues_,
        'selected': selector.get_support(),
    })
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
    ranked = table.sort_values('anova_f_score')
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ranked.feature, ranked.anova_f_score,
            color=['#28786f' if s else '#a0a0a0' for s in ranked.selected])
    ax.set_xlabel('ANOVA F-score')
    ax.set_title(f'{wine_type.title()} wine – training-set ANOVA F-scores\n'
                 f'Green = top {int(table.selected.sum())} selected features')
    fig.tight_layout()
    fig.savefig(figures / f'{wine_type}_anova_f_score.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=int, default=5,
                        help='Number of features; the model experiments use 5')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Holdout fraction; use 0.2 to match the models')
    parser.add_argument('--seed', type=int, default=RANDOM_STATE,
                        help='Split seed; use 42 to match the models')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    for wine in ('red', 'white'):
        df = pd.read_csv(args.root / 'data' / f'winequality-{wine}.csv', sep=';')
        raw_rows = len(df)
        df = df.drop_duplicates()
        X, y = df.drop(columns='quality'), df['quality']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.seed, stratify=y)
        _, table = analyze_features(X_train, y_train, args.k)
        save_results(table, wine, args.root / 'results')
        print(f'\n{wine.upper()} | raw: {raw_rows} | duplicates removed: {raw_rows-len(df)} | train: {len(X_train)} | test: {len(X_test)}')
        print(table.to_string(index=False))
        print('Selected:', table.loc[table.selected, 'feature'].tolist())


if __name__ == '__main__':
    main()
