"""
Visualization utilities
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_rating_distribution(ratings_df, save_path=None):
    """
    Plot distribution of ratings
    
    Args:
        ratings_df: DataFrame with rating column
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(8, 5))
    ratings_df['rating'].value_counts().sort_index().plot(kind='bar', color='steelblue')
    plt.title('Rating Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Rating', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.xticks(rotation=0)
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_model_comparison(results_dict, metric='rmse', save_path=None):
    """
    Plot comparison of different models. Supports any number of models.

    Args:
        results_dict: Dictionary mapping model name → metric value (float),
                      OR model name → dict with keys 'rmse', 'mae', etc.
        metric      : Which metric to plot when values are dicts (default 'rmse')
        save_path   : Path to save figure (optional)
    """
    # Support both flat {name: float} and nested {name: {rmse: ..., mae: ...}}
    models = list(results_dict.keys())
    values = []
    for v in results_dict.values():
        if isinstance(v, dict):
            values.append(float(v.get(metric, v.get('RMSE', 0))))
        else:
            values.append(float(v))

    # Generate a distinct colour palette regardless of how many models there are
    palette = plt.cm.tab10.colors          # 10 visually distinct colours
    colours = [palette[i % len(palette)] for i in range(len(models))]

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.6), 6))
    bars = ax.bar(models, values, color=colours, edgecolor='white', linewidth=0.8)

    ax.set_title(f'Model Comparison — {metric.upper()} (lower is better)',
                 fontsize=14, fontweight='bold')
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_xlabel('Model', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=20, ha='right')

    # Value labels on top of each bar
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.002,
                f'{val:.4f}',
                ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_2d_projection(embeddings, labels, title='2D Movie Projection', save_path=None):
    """
    Plot 2D projection of movie embeddings
    
    Args:
        embeddings: 2D array of shape (n_movies, 2)
        labels: Movie labels/titles
        title: Plot title
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(12, 10))
    plt.scatter(embeddings[:, 0], embeddings[:, 1], alpha=0.6, s=50)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Component 1', fontsize=12)
    plt.ylabel('Component 2', fontsize=12)
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
