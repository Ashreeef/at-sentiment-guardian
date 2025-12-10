"""Evaluation metrics and utilities."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str] = None) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of label names
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_micro': f1_score(y_true, y_pred, average='micro'),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted'),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted'),
    }
    
    # Per-class F1 scores
    f1_per_class = f1_score(y_true, y_pred, average=None)
    if labels:
        for i, label in enumerate(labels):
            if i < len(f1_per_class):
                metrics[f'f1_{label}'] = f1_per_class[i]
    
    return metrics


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str] = None
) -> str:
    """
    Print sklearn classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: List of class names
        
    Returns:
        Classification report string
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        digits=3
    )
    print(report)
    return report


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    normalize: bool = False,
    figsize: tuple = (12, 10),
    save_path: str = None
):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: List of class names
        normalize: Whether to normalize the confusion matrix
        figsize: Figure size
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = 'Normalized Confusion Matrix'
    else:
        fmt = 'd'
        title = 'Confusion Matrix'
    
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
    )
    plt.title(title, fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str = "Model Evaluation"
) -> Dict[str, Any]:
    """
    Comprehensive model evaluation with metrics and visualizations.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        title: Title for the evaluation
        
    Returns:
        Dictionary of metrics
    """
    print("=" * 80)
    print(f"{title}")
    print("=" * 80)
    
    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, class_names)
    
    print(f"\n📊 Overall Metrics:")
    print(f"  Accuracy:          {metrics['accuracy']:.3f}")
    print(f"  F1 (Weighted):     {metrics['f1_weighted']:.3f}")
    print(f"  F1 (Macro):        {metrics['f1_macro']:.3f}")
    print(f"  Precision (Weighted): {metrics['precision_weighted']:.3f}")
    print(f"  Recall (Weighted):    {metrics['recall_weighted']:.3f}")
    
    # Classification report
    print(f"\n📋 Classification Report:")
    print_classification_report(y_true, y_pred, target_names=class_names)
    
    # Plot confusion matrix
    print(f"\n🔍 Confusion Matrix:")
    plot_confusion_matrix(y_true, y_pred, class_names, normalize=False)
    plot_confusion_matrix(y_true, y_pred, class_names, normalize=True)
    
    return metrics


def get_misclassified_examples(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_to_label: Dict[int, str],
    n_examples: int = 5
) -> pd.DataFrame:
    """
    Get examples of misclassified instances.
    
    Args:
        df: DataFrame with original data
        y_true: True labels
        y_pred: Predicted labels
        id_to_label: Mapping from label ID to label name
        n_examples: Number of examples to show per error type
        
    Returns:
        DataFrame with misclassified examples
    """
    df_copy = df.copy()
    df_copy['y_true'] = y_true
    df_copy['y_pred'] = y_pred
    df_copy['correct'] = y_true == y_pred
    
    # Get misclassifications
    misclassified = df_copy[~df_copy['correct']]
    
    if len(misclassified) == 0:
        print("No misclassifications! Perfect predictions!")
        return pd.DataFrame()
    
    print(f"\nTotal misclassifications: {len(misclassified)} / {len(df)} ({len(misclassified)/len(df)*100:.1f}%)")
    
    # Sample some examples
    examples = misclassified.sample(min(n_examples, len(misclassified)))
    
    result = examples[['comment', 'y_true', 'y_pred']].copy()
    result['true_label'] = result['y_true'].map(id_to_label)
    result['pred_label'] = result['y_pred'].map(id_to_label)
    
    return result[['comment', 'true_label', 'pred_label']]
