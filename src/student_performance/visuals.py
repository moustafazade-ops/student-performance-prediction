"""Export vector PDF and 300-dpi PNG; every figure carries provenance."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def plot_results(training, output, provenance):
    out = Path(output)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    def save(fig, name):
        fig.suptitle(f'{provenance.upper()} — Student Academic Performance Prediction', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .95))
        for ext in ['png', 'pdf']:
            fig.savefig(out / f'{name}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    training.next_score.hist(ax=ax[0], bins=25, color='#247a92'); ax[0].set(xlabel='Next score (training only)', ylabel='Count')
    training.isna().mean().sort_values().plot.barh(ax=ax[1], color='#247a92'); ax[1].set(xlabel='Missing fraction (training only)')
    save(fig, 'training_eda')
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = training.select_dtypes('number').corr()
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(corr)), corr.columns, rotation=75, ha='right')
    ax.set_yticks(range(len(corr)), corr.columns); fig.colorbar(im, ax=ax, label='Pearson correlation (association only)')
    save(fig, 'training_correlations')
    metrics = pd.read_csv(out / 'metrics.csv')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (experiment, group) in zip(axes, metrics.groupby('experiment')):
        ax.bar(group.model, group.mae, color='#247a92'); ax.tick_params(axis='x', rotation=60)
        ax.set(title=experiment, ylabel='Held-out MAE (score points)')
    save(fig, 'model_comparison')
    errors = pd.read_csv(out / 'errors.csv')
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (experiment, group) in zip(axes, errors.groupby('experiment')):
        ax.scatter(group.predicted, group.residual, alpha=.5, s=12); ax.axhline(0, color='black', lw=1)
        ax.set(title=experiment, xlabel='Predicted score', ylabel='Actual − predicted')
    save(fig, 'residuals')
    importance = pd.read_csv(out / 'importance.csv')
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (experiment, group) in zip(axes, importance.groupby('experiment')):
        grouped = group.groupby('feature').importance.agg(['mean', 'std']).sort_values('mean')
        ax.barh(grouped.index, grouped['mean'], xerr=grouped['std'].fillna(0), color='#247a92')
        ax.set(title=experiment, xlabel='CV permutation Δ MAE ± fold SD')
    save(fig, 'feature_importance')
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, experiment in zip(axes, sorted(errors.experiment.unique())):
        curve = pd.read_csv(out / f'{experiment}_learning.csv')
        ax.plot(curve.n_train, curve.train_mae, 'o-', label='Training')
        ax.plot(curve.n_train, curve.cv_mae, 'o-', label='Validation')
        ax.set(title=experiment, xlabel='Training observations per fold', ylabel='MAE'); ax.legend()
    save(fig, 'learning_curves')
