"""Compare saved model results without retraining any classifier."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results' / 'tables'
FIGURES = ROOT / 'results' / 'figures' / 'evaluation'

ORDER = [
    'DT\nAll 11', 'DT\nSelected 5',
    'KNN\nAll 11\nUnscaled', 'KNN\nAll 11\nScaled',
    'KNN\nSelected 5\nUnscaled', 'KNN\nSelected 5\nScaled',
    'RF\nAll 11', 'RF\nSelected 5',
]


def load_results():
    dt = pd.read_csv(TABLES / 'decision_tree' / 'decision_tree_results.csv')
    knn = pd.read_csv(TABLES / 'knn' / 'knn_results.csv')
    rf = pd.read_csv(TABLES / 'random_forest' / 'random_forest_aligned' / 'random_forest_metrics.csv')

    dt = dt.rename(columns={'wine': 'dataset'})
    rf = rf.rename(columns={'features': 'feature_set', 'accuracy': 'test_accuracy',
                            'f1_macro': 'test_macro_f1'})
    feature_labels = {'all': 'All 11', 'selected': 'Selected 5'}
    dt['configuration'] = 'DT\n' + dt['feature_set'].map(feature_labels)
    knn['configuration'] = ('KNN\n' + knn['feature_set'].map(feature_labels)
                            + '\n' + knn['scaling'].str.capitalize())
    rf['configuration'] = 'RF\n' + rf['feature_set'].map(feature_labels)
    columns = ['dataset', 'configuration', 'cv_macro_f1', 'test_accuracy', 'test_macro_f1']
    results = pd.concat([dt[columns], knn[columns], rf[columns]], ignore_index=True)
    if len(results) != 16 or results.duplicated(['dataset', 'configuration']).any():
        raise ValueError('Expected 16 unique model configurations.')
    return results


def plot_comparison(results, metric, title, ylabel, filename, percentage=False):
    values = results.pivot(index='configuration', columns='dataset', values=metric).reindex(ORDER)
    if values.isna().any().any():
        raise ValueError('A model configuration is missing.')
    x = np.arange(len(ORDER))
    width = 0.36
    if percentage:
        values = values * 100
    fig, ax = plt.subplots(figsize=(12, 5.3))
    red = ax.bar(x - width / 2, values['red'], width,
             label='Red wine', color='#8B2635')
    white = ax.bar(x + width / 2, values['white'], width,
               label='White wine', color='#B89B4D')
    for bars in (red, white):
        labels = [f'{bar.get_height():.2f}%' if percentage else f'{bar.get_height():.4f}'
                  for bar in bars]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
    ax.set_xticks(x, ORDER, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=14)
    ax.set_ylim(0, 70 if percentage else 0.40)
    ax.legend(loc='upper right', frameon=False, ncol=2)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    results = load_results()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_comparison(results, 'test_accuracy', 'Test Accuracy Comparison',
                    'Accuracy (%)', 'model_accuracy_comparison.png', percentage=True)
    plot_comparison(results, 'test_macro_f1', 'Test Macro F1-score Comparison',
                    'Macro F1-score', 'model_macro_f1_comparison.png')
    print(f'Comparison figures saved to {FIGURES}')


if __name__ == '__main__':
    main()
