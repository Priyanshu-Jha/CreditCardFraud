"""
Model Retraining Script for Fraud Detection
Supports retraining when new data arrives
"""

import os
import sys
import json
import logging
import shutil
from datetime import datetime
from typing import Optional, Dict
import argparse

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import run_training_pipeline
from evaluate import ModelEvaluator, evaluate_saved_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_next_version(models_dir: str = "models") -> str:
    """
    Get the next model version number.
    
    Args:
        models_dir: Directory containing model versions
    
    Returns:
        Next version string (e.g., 'v2', 'v3')
    """
    if not os.path.exists(models_dir):
        return "v1"
    
    existing_versions = [
        d for d in os.listdir(models_dir) 
        if os.path.isdir(os.path.join(models_dir, d)) and d.startswith('v')
    ]
    
    if not existing_versions:
        return "v1"
    
    # Extract version numbers
    version_nums = []
    for v in existing_versions:
        try:
            num = int(v[1:])  # Remove 'v' prefix
            version_nums.append(num)
        except ValueError:
            continue
    
    if not version_nums:
        return "v1"
    
    next_num = max(version_nums) + 1
    return f"v{next_num}"


def backup_current_model(
    current_version: str = "v1",
    models_dir: str = "models"
) -> Optional[str]:
    """
    Backup the current model before retraining.
    
    Args:
        current_version: Current model version
        models_dir: Models directory
    
    Returns:
        Backup path if successful, None otherwise
    """
    current_path = os.path.join(models_dir, current_version)
    
    if not os.path.exists(current_path):
        logger.info("No existing model to backup")
        return None
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(models_dir, "backups", f"{current_version}_{timestamp}")
    
    os.makedirs(os.path.dirname(backup_path), exist_ok=True)
    shutil.copytree(current_path, backup_path)
    
    logger.info(f"Backed up {current_version} to {backup_path}")
    return backup_path


def compare_models(
    old_model_path: str,
    new_model_path: str,
    data_path: str,
    metrics_to_compare: list = ['f1_score', 'roc_auc', 'precision', 'recall']
) -> Dict:
    """
    Compare old and new models.
    
    Args:
        old_model_path: Path to old model
        new_model_path: Path to new model
        data_path: Path to processed data
        metrics_to_compare: Metrics to compare
    
    Returns:
        Comparison results dictionary
    """
    import joblib
    
    logger.info("Comparing models...")
    
    # Load processed data
    processed_data = joblib.load(data_path)
    X_test = processed_data['X_test']
    y_test = processed_data['y_test']
    
    evaluator = ModelEvaluator()
    
    # Evaluate old model
    old_model = joblib.load(old_model_path)
    old_metrics = evaluator.evaluate_model(old_model, X_test, y_test, "Old Model")
    
    # Evaluate new model
    new_model = joblib.load(new_model_path)
    new_metrics = evaluator.evaluate_model(new_model, X_test, y_test, "New Model")
    
    # Compare
    comparison = {
        'old_model': old_metrics,
        'new_model': new_metrics,
        'improvements': {},
        'recommendation': None
    }
    
    improved = 0
    degraded = 0
    
    for metric in metrics_to_compare:
        old_val = old_metrics.get(metric, 0)
        new_val = new_metrics.get(metric, 0)
        diff = new_val - old_val
        pct_change = (diff / old_val * 100) if old_val > 0 else 0
        
        comparison['improvements'][metric] = {
            'old': old_val,
            'new': new_val,
            'difference': diff,
            'percent_change': pct_change
        }
        
        if diff > 0:
            improved += 1
        elif diff < 0:
            degraded += 1
    
    # Make recommendation
    if improved > degraded:
        comparison['recommendation'] = 'DEPLOY_NEW'
        logger.info("Recommendation: DEPLOY NEW MODEL (improvements detected)")
    elif degraded > improved:
        comparison['recommendation'] = 'KEEP_OLD'
        logger.info("Recommendation: KEEP OLD MODEL (degradation detected)")
    else:
        comparison['recommendation'] = 'MANUAL_REVIEW'
        logger.info("Recommendation: MANUAL REVIEW (mixed results)")
    
    return comparison


def retrain_model(
    data_path: str = "data/creditcard.csv",
    new_data_path: Optional[str] = None,
    auto_deploy: bool = False,
    use_smote: bool = True,
    selection_metric: str = "f1_score",
    min_improvement: float = 0.01
) -> Dict:
    """
    Retrain the model with new data.
    
    Args:
        data_path: Original data path
        new_data_path: Path to new data (if any)
        auto_deploy: Whether to auto-deploy if improved
        use_smote: Whether to use SMOTE
        selection_metric: Metric for model selection
        min_improvement: Minimum improvement required for auto-deploy
    
    Returns:
        Retraining results
    """
    logger.info("="*60)
    logger.info("Starting Model Retraining Pipeline")
    logger.info("="*60)
    
    # Determine data path
    training_data = new_data_path if new_data_path and os.path.exists(new_data_path) else data_path
    logger.info(f"Using data from: {training_data}")
    
    # Get current and next versions
    current_version = "v1"
    next_version = get_next_version()
    logger.info(f"Current version: {current_version}")
    logger.info(f"New version: {next_version}")
    
    # Backup current model
    backup_path = backup_current_model(current_version)
    
    # Train new model
    logger.info(f"\nTraining new model (version {next_version})...")
    training_results = run_training_pipeline(
        data_path=training_data,
        model_version=next_version,
        use_smote=use_smote,
        perform_cv=False,
        selection_metric=selection_metric
    )
    
    results = {
        'new_version': next_version,
        'training_results': {
            'best_model': training_results['best_model_name'],
            'model_path': training_results['best_model_path']
        },
        'backup_path': backup_path,
        'deployed': False
    }
    
    # Compare with previous model if exists
    old_model_path = f"models/{current_version}/model.pkl"
    new_model_path = training_results['best_model_path']
    
    if os.path.exists(old_model_path) and backup_path:
        old_data_path = f"models/{current_version}/processed_data.pkl"
        if os.path.exists(old_data_path):
            comparison = compare_models(
                old_model_path=os.path.join(backup_path, "model.pkl"),
                new_model_path=new_model_path,
                data_path=f"models/{next_version}/processed_data.pkl"
            )
            results['comparison'] = comparison
            
            # Auto-deploy if enabled and improved
            if auto_deploy and comparison['recommendation'] == 'DEPLOY_NEW':
                improvement = comparison['improvements'].get(
                    selection_metric, {}
                ).get('difference', 0)
                
                if improvement >= min_improvement:
                    logger.info(f"Auto-deploying new model (improvement: {improvement:.4f})")
                    promote_model(next_version)
                    results['deployed'] = True
                else:
                    logger.info(f"Improvement ({improvement:.4f}) below threshold ({min_improvement})")
    else:
        logger.info("No previous model for comparison. New model ready for deployment.")
        if auto_deploy:
            promote_model(next_version)
            results['deployed'] = True
    
    # Save retraining log
    log_path = f"models/{next_version}/retrain_log.json"
    with open(log_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'data_path': training_data,
            'version': next_version,
            'deployed': results['deployed'],
            'comparison': results.get('comparison', None)
        }, f, indent=2, default=str)
    
    logger.info(f"\nRetraining complete. Log saved to {log_path}")
    
    return results


def promote_model(version: str, target_version: str = "v1"):
    """
    Promote a model version to be the active version.
    
    Args:
        version: Version to promote
        target_version: Target version name (default: v1)
    """
    logger.info(f"Promoting {version} to {target_version}...")
    
    source_path = f"models/{version}"
    target_path = f"models/{target_version}"
    
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Source version {version} not found")
    
    # Backup existing target
    if os.path.exists(target_path) and version != target_version:
        backup_current_model(target_version)
        shutil.rmtree(target_path)
    
    # Copy new version to target
    if version != target_version:
        shutil.copytree(source_path, target_path)
        logger.info(f"Model {version} promoted to {target_version}")
    
    return target_path


def schedule_retrain(interval_hours: int = 24):
    """
    Simple scheduler for periodic retraining.
    In production, use proper schedulers like Airflow or Celery.
    """
    import time
    
    logger.info(f"Starting retraining scheduler (interval: {interval_hours} hours)")
    
    while True:
        try:
            logger.info(f"\n{'='*60}")
            logger.info(f"Scheduled retraining at {datetime.now()}")
            logger.info(f"{'='*60}")
            
            retrain_model(auto_deploy=True)
            
        except Exception as e:
            logger.error(f"Retraining failed: {str(e)}")
        
        # Sleep until next run
        sleep_seconds = interval_hours * 3600
        logger.info(f"Next retraining in {interval_hours} hours...")
        time.sleep(sleep_seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrain fraud detection model")
    
    parser.add_argument(
        '--data', '-d',
        default='data/creditcard.csv',
        help='Path to training data'
    )
    parser.add_argument(
        '--new-data', '-n',
        default=None,
        help='Path to new data for retraining'
    )
    parser.add_argument(
        '--auto-deploy', '-a',
        action='store_true',
        help='Automatically deploy if model improves'
    )
    parser.add_argument(
        '--no-smote',
        action='store_true',
        help='Disable SMOTE for class balancing'
    )
    parser.add_argument(
        '--metric', '-m',
        default='f1_score',
        choices=['f1_score', 'roc_auc', 'precision', 'recall'],
        help='Metric for model selection'
    )
    parser.add_argument(
        '--schedule', '-s',
        type=int,
        default=None,
        help='Run scheduled retraining every N hours'
    )
    
    args = parser.parse_args()
    
    if args.schedule:
        schedule_retrain(interval_hours=args.schedule)
    else:
        results = retrain_model(
            data_path=args.data,
            new_data_path=args.new_data,
            auto_deploy=args.auto_deploy,
            use_smote=not args.no_smote,
            selection_metric=args.metric
        )
        
        print("\n" + "="*60)
        print("Retraining Results")
        print("="*60)
        print(f"New version: {results['new_version']}")
        print(f"Best model: {results['training_results']['best_model']}")
        print(f"Deployed: {results['deployed']}")
        
        if 'comparison' in results:
            print(f"Recommendation: {results['comparison']['recommendation']}")
