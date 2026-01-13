"""
Model Evaluation Module for Fraud Detection System
Comprehensive evaluation metrics for classification models
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    average_precision_score
)
import logging
import os
from typing import Any, Dict, Optional, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for fraud detection.
    Focuses on metrics important for imbalanced classification.
    """
    
    def __init__(self, output_dir: str = "models/v1/evaluation"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def evaluate_model(
        self, 
        model: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        model_name: str = "Model"
    ) -> Dict[str, float]:
        """
        Evaluate model on test data with multiple metrics.
        
        Args:
            model: Trained model with predict and predict_proba methods
            X_test: Test features
            y_test: True labels
            model_name: Name for logging
        
        Returns:
            Dictionary of metric name -> value
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Get predictions
        y_pred = model.predict(X_test)
        
        # Get probability predictions (for ROC-AUC)
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred  # Fall back to predictions
        
        # Calculate metrics
        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y_test, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_test, y_prob)),
            'average_precision': float(average_precision_score(y_test, y_prob))
        }
        
        # Calculate confusion matrix values
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        
        # Specificity (True Negative Rate)
        metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        
        # Log results
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def print_classification_report(
        self, 
        model: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        model_name: str = "Model"
    ):
        """Print detailed classification report."""
        y_pred = model.predict(X_test)
        
        print(f"\n{'='*60}")
        print(f"Classification Report - {model_name}")
        print(f"{'='*60}")
        print(classification_report(
            y_test, y_pred,
            target_names=['Legitimate', 'Fraud']
        ))
    
    def plot_confusion_matrix(
        self, 
        model: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        model_name: str = "Model",
        save: bool = True
    ) -> plt.Figure:
        """Plot confusion matrix heatmap."""
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Legitimate', 'Fraud'],
            yticklabels=['Legitimate', 'Fraud'],
            ax=ax
        )
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        ax.set_title(f'Confusion Matrix - {model_name}')
        
        if save:
            save_path = os.path.join(self.output_dir, f'{model_name.lower()}_confusion_matrix.png')
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.close(fig)
        return fig
    
    def plot_roc_curve(
        self, 
        model: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        model_name: str = "Model",
        save: bool = True
    ) -> plt.Figure:
        """Plot ROC curve."""
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.predict(X_test)
        
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - {model_name}')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        if save:
            save_path = os.path.join(self.output_dir, f'{model_name.lower()}_roc_curve.png')
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"ROC curve saved to {save_path}")
        
        plt.close(fig)
        return fig
    
    def plot_precision_recall_curve(
        self, 
        model: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        model_name: str = "Model",
        save: bool = True
    ) -> plt.Figure:
        """Plot Precision-Recall curve (important for imbalanced data)."""
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.predict(X_test)
        
        precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
        avg_precision = average_precision_score(y_test, y_prob)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='green', lw=2,
                label=f'PR curve (AP = {avg_precision:.4f})')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'Precision-Recall Curve - {model_name}')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        if save:
            save_path = os.path.join(self.output_dir, f'{model_name.lower()}_pr_curve.png')
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"PR curve saved to {save_path}")
        
        plt.close(fig)
        return fig
    
    def plot_all_curves(
        self, 
        model: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        model_name: str = "Model"
    ):
        """Generate all evaluation plots."""
        self.plot_confusion_matrix(model, X_test, y_test, model_name)
        self.plot_roc_curve(model, X_test, y_test, model_name)
        self.plot_precision_recall_curve(model, X_test, y_test, model_name)
    
    def find_optimal_threshold(
        self, 
        model: Any, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        metric: str = 'f1'
    ) -> Tuple[float, float]:
        """
        Find optimal classification threshold based on a metric.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: True labels
            metric: 'f1', 'precision', or 'recall'
        
        Returns:
            Tuple of (optimal_threshold, best_score)
        """
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            return 0.5, 0.0
        
        thresholds = np.arange(0.1, 0.9, 0.05)
        best_threshold = 0.5
        best_score = 0
        
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            
            if metric == 'f1':
                score = f1_score(y_test, y_pred, zero_division=0)
            elif metric == 'precision':
                score = precision_score(y_test, y_pred, zero_division=0)
            elif metric == 'recall':
                score = recall_score(y_test, y_pred, zero_division=0)
            else:
                score = f1_score(y_test, y_pred, zero_division=0)
            
            if score > best_score:
                best_score = score
                best_threshold = thresh
        
        logger.info(f"Optimal threshold for {metric}: {best_threshold:.2f} (score: {best_score:.4f})")
        
        return best_threshold, best_score
    
    def compare_models(
        self, 
        results: Dict[str, Dict],
        save: bool = True
    ) -> plt.Figure:
        """
        Create comparison visualization for multiple models.
        
        Args:
            results: Dictionary with model names as keys and metrics as values
        """
        models = list(results.keys())
        metrics = ['precision', 'recall', 'f1_score', 'roc_auc']
        
        data = []
        for model_name in models:
            for metric in metrics:
                data.append({
                    'Model': model_name,
                    'Metric': metric.replace('_', ' ').title(),
                    'Value': results[model_name]['metrics'].get(metric, 0)
                })
        
        df = pd.DataFrame(data)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(metrics))
        width = 0.25
        
        for i, model_name in enumerate(models):
            model_data = df[df['Model'] == model_name]['Value'].values
            ax.bar(x + i * width, model_data, width, label=model_name)
        
        ax.set_ylabel('Score')
        ax.set_title('Model Comparison')
        ax.set_xticks(x + width)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.legend()
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')
        
        if save:
            save_path = os.path.join(self.output_dir, 'model_comparison.png')
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Model comparison plot saved to {save_path}")
        
        plt.close(fig)
        return fig


def evaluate_saved_model(
    model_path: str,
    data_path: str,
    model_name: str = "SavedModel"
) -> Dict[str, float]:
    """
    Evaluate a saved model on new data.
    
    Args:
        model_path: Path to saved model (.pkl)
        data_path: Path to processed data (.pkl)
        model_name: Name for reporting
    
    Returns:
        Dictionary of evaluation metrics
    """
    import joblib
    
    # Load model
    model = joblib.load(model_path)
    logger.info(f"Loaded model from {model_path}")
    
    # Load processed data
    processed_data = joblib.load(data_path)
    X_test = processed_data['X_test']
    y_test = processed_data['y_test']
    
    # Evaluate
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_model(model, X_test, y_test, model_name)
    evaluator.print_classification_report(model, X_test, y_test, model_name)
    evaluator.plot_all_curves(model, X_test, y_test, model_name)
    
    return metrics


if __name__ == "__main__":
    # Example usage for evaluating a saved model
    import sys
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        data_path = sys.argv[2] if len(sys.argv) > 2 else "models/v1/processed_data.pkl"
        
        metrics = evaluate_saved_model(model_path, data_path)
        print("\nEvaluation Results:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    else:
        print("Usage: python evaluate.py <model_path> [data_path]")
        print("Example: python evaluate.py models/v1/model.pkl models/v1/processed_data.pkl")
