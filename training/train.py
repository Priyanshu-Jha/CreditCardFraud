"""
Model Training Module for Fraud Detection System
Trains multiple models and saves the best one
"""

import numpy as np
import pandas as pd
import joblib
import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, Tuple, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

from data_preprocessing import FraudDataPreprocessor, run_preprocessing_pipeline
from evaluate import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FraudModelTrainer:
    """
    Trains and compares multiple ML models for fraud detection.
    """
    
    def __init__(self, model_version: str = "v1"):
        self.model_version = model_version
        self.models = {}
        self.results = {}
        self.best_model_name = None
        self.best_model = None
        
    def get_models(self, class_weights: Optional[dict] = None) -> Dict[str, Any]:
        """
        Initialize models to train.
        
        Args:
            class_weights: Dictionary of class weights for imbalanced data
        
        Returns:
            Dictionary of model name -> model instance
        """
        # Scale weights for XGBoost (expects scale_pos_weight parameter)
        scale_pos_weight = class_weights[1] / class_weights[0] if class_weights else 1
        
        models = {
            "LogisticRegression": LogisticRegression(
                class_weight=class_weights,
                max_iter=1000,
                random_state=42,
                solver='lbfgs',
                n_jobs=-1
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=100,
                class_weight=class_weights,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            ),
            "XGBoost": XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            )
        }
        
        return models
    
    def train_model(
        self, 
        model: Any, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        model_name: str
    ) -> Any:
        """Train a single model."""
        logger.info(f"Training {model_name}...")
        
        start_time = datetime.now()
        model.fit(X_train, y_train)
        training_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"{model_name} trained in {training_time:.2f} seconds")
        
        return model, training_time
    
    def cross_validate_model(
        self, 
        model: Any, 
        X: np.ndarray, 
        y: np.ndarray,
        model_name: str,
        cv: int = 5
    ) -> Dict[str, float]:
        """Perform cross-validation on a model."""
        logger.info(f"Cross-validating {model_name}...")
        
        cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        # Calculate multiple metrics
        scoring_metrics = ['roc_auc', 'f1', 'precision', 'recall']
        cv_results = {}
        
        for metric in scoring_metrics:
            scores = cross_val_score(model, X, y, cv=cv_strategy, scoring=metric, n_jobs=-1)
            cv_results[f'cv_{metric}_mean'] = float(scores.mean())
            cv_results[f'cv_{metric}_std'] = float(scores.std())
            
        logger.info(f"{model_name} CV ROC-AUC: {cv_results['cv_roc_auc_mean']:.4f} "
                   f"(+/- {cv_results['cv_roc_auc_std']:.4f})")
        
        return cv_results
    
    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        class_weights: Optional[dict] = None,
        perform_cv: bool = True
    ) -> Dict[str, Dict]:
        """
        Train all models and evaluate them.
        
        Returns:
            Dictionary with results for each model
        """
        self.models = self.get_models(class_weights)
        evaluator = ModelEvaluator()
        
        all_results = {}
        
        for name, model in self.models.items():
            logger.info(f"\n{'='*50}")
            logger.info(f"Training {name}")
            logger.info(f"{'='*50}")
            
            # Train model
            trained_model, training_time = self.train_model(
                model, X_train, y_train, name
            )
            
            # Evaluate on test set
            evaluation_results = evaluator.evaluate_model(
                trained_model, X_test, y_test, name
            )
            
            # Cross-validation (optional - can be slow)
            if perform_cv:
                cv_results = self.cross_validate_model(
                    trained_model, X_train, y_train, name
                )
                evaluation_results.update(cv_results)
            
            evaluation_results['training_time'] = training_time
            
            all_results[name] = {
                'model': trained_model,
                'metrics': evaluation_results
            }
            
            # Print summary
            evaluator.print_classification_report(trained_model, X_test, y_test, name)
        
        self.results = all_results
        return all_results
    
    def select_best_model(
        self, 
        metric: str = 'f1_score',
        results: Optional[Dict] = None
    ) -> Tuple[str, Any]:
        """
        Select the best model based on a specific metric.
        
        Args:
            metric: Metric to use for selection (default: f1_score)
            results: Results dictionary (uses self.results if not provided)
        
        Returns:
            Tuple of (best_model_name, best_model)
        """
        results = results or self.results
        
        best_score = -1
        best_name = None
        
        logger.info(f"\nSelecting best model based on {metric}...")
        
        for name, data in results.items():
            score = data['metrics'].get(metric, 0)
            logger.info(f"  {name}: {metric}={score:.4f}")
            
            if score > best_score:
                best_score = score
                best_name = name
        
        self.best_model_name = best_name
        self.best_model = results[best_name]['model']
        
        logger.info(f"\nBest model: {best_name} with {metric}={best_score:.4f}")
        
        return best_name, self.best_model
    
    def save_model(
        self, 
        model: Any, 
        model_name: str,
        save_path: str = "models",
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Save model with versioning.
        
        Args:
            model: Trained model to save
            model_name: Name of the model
            save_path: Base path for saving
            metadata: Additional metadata to save
        
        Returns:
            Path to saved model
        """
        version_path = os.path.join(save_path, self.model_version)
        os.makedirs(version_path, exist_ok=True)
        
        # Save model
        model_path = os.path.join(version_path, "model.pkl")
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save metadata
        if metadata is None:
            metadata = {}
        
        metadata.update({
            'model_name': model_name,
            'model_version': self.model_version,
            'saved_at': datetime.now().isoformat(),
            'model_path': model_path
        })
        
        # Add metrics if available
        if model_name in self.results:
            metadata['metrics'] = self.results[model_name]['metrics']
        
        metadata_path = os.path.join(version_path, "metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.info(f"Metadata saved to {metadata_path}")
        
        return model_path
    
    def save_all_models(self, save_path: str = "models") -> Dict[str, str]:
        """Save all trained models."""
        saved_paths = {}
        
        for name, data in self.results.items():
            model_path = self.save_model(
                data['model'],
                name,
                save_path=os.path.join(save_path, self.model_version, name.lower())
            )
            saved_paths[name] = model_path
        
        return saved_paths
    
    def generate_comparison_report(self) -> pd.DataFrame:
        """Generate a comparison report of all models."""
        comparison_data = []
        
        for name, data in self.results.items():
            metrics = data['metrics']
            comparison_data.append({
                'Model': name,
                'Accuracy': metrics.get('accuracy', 0),
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1-Score': metrics.get('f1_score', 0),
                'ROC-AUC': metrics.get('roc_auc', 0),
                'Training Time (s)': metrics.get('training_time', 0)
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('F1-Score', ascending=False)
        
        return df


def run_training_pipeline(
    data_path: str = "data/creditcard.csv",
    model_version: str = "v1",
    use_smote: bool = True,
    perform_cv: bool = False,  # Set to False for faster training
    selection_metric: str = "f1_score"
) -> Dict[str, Any]:
    """
    Run the complete training pipeline.
    
    Args:
        data_path: Path to the dataset
        model_version: Version string for model saving
        use_smote: Whether to use SMOTE for class balancing
        perform_cv: Whether to perform cross-validation
        selection_metric: Metric for selecting best model
    
    Returns:
        Dictionary with training results
    """
    logger.info("="*60)
    logger.info("Starting Fraud Detection Training Pipeline")
    logger.info("="*60)
    
    # Step 1: Preprocess data
    logger.info("\nStep 1: Data Preprocessing")
    processed_data = run_preprocessing_pipeline(
        data_path=data_path,
        use_smote=use_smote,
        save_path=f"models/{model_version}/"
    )
    
    # Step 2: Train models
    logger.info("\nStep 2: Model Training")
    trainer = FraudModelTrainer(model_version=model_version)
    
    results = trainer.train_all_models(
        X_train=processed_data['X_train'],
        y_train=processed_data['y_train'],
        X_test=processed_data['X_test'],
        y_test=processed_data['y_test'],
        class_weights=processed_data['class_weights'],
        perform_cv=perform_cv
    )
    
    # Step 3: Select best model
    logger.info("\nStep 3: Model Selection")
    best_name, best_model = trainer.select_best_model(metric=selection_metric)
    
    # Step 4: Save best model
    logger.info("\nStep 4: Saving Best Model")
    model_path = trainer.save_model(
        best_model,
        best_name,
        save_path="models",
        metadata={
            'use_smote': use_smote,
            'selection_metric': selection_metric,
            'data_stats': processed_data['stats']
        }
    )
    
    # Generate comparison report
    comparison_df = trainer.generate_comparison_report()
    logger.info("\n" + "="*60)
    logger.info("Model Comparison Report")
    logger.info("="*60)
    print(comparison_df.to_string(index=False))
    
    # Save comparison report
    report_path = f"models/{model_version}/comparison_report.csv"
    comparison_df.to_csv(report_path, index=False)
    logger.info(f"\nComparison report saved to {report_path}")
    
    return {
        'best_model_name': best_name,
        'best_model_path': model_path,
        'comparison_report': comparison_df,
        'all_results': results
    }


if __name__ == "__main__":
    # Run the training pipeline
    results = run_training_pipeline(
        data_path="data/creditcard.csv",
        model_version="v1",
        use_smote=True,
        perform_cv=False,  # Set to True for more thorough evaluation
        selection_metric="f1_score"
    )
    
    print("\n" + "="*60)
    print("Training Pipeline Complete!")
    print("="*60)
    print(f"Best Model: {results['best_model_name']}")
    print(f"Model saved at: {results['best_model_path']}")
