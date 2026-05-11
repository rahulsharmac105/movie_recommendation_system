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


def plot_model_comparison(results_dict, save_path=None):
    """
    Plot comparison of different models
    
    Args:
        results_dict: Dictionary with model names as keys and RMSE as values
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 6))
    models = list(results_dict.keys())
    rmse_values = list(results_dict.values())
    
    bars = plt.bar(models, rmse_values, color=['coral', 'steelblue'])
    plt.title('Model Comparison - RMSE', fontsize=14, fontweight='bold')
    plt.ylabel('RMSE (Lower is Better)', fontsize=12)
    plt.xlabel('Model', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=11)
    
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
