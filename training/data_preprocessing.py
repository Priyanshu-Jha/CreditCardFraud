"""
Data Preprocessing Module for Fraud Detection System
Handles data loading, cleaning, class imbalance, and train/test splitting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os
from typing import Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDataPreprocessor:
    """
    Handles all data preprocessing for credit card fraud detection.
    Includes class imbalance handling via SMOTE and class weights computation.
    """
    
    def __init__(self, data_path: str = "data/creditcard.csv"):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_data(self) -> pd.DataFrame:
        """Load credit card transaction data from CSV."""
        logger.info(f"Loading data from {self.data_path}")
        
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Dataset not found at {self.data_path}. "
                "Please download the Credit Card Fraud Detection dataset from Kaggle."
            )
        
        df = pd.read_csv(self.data_path)
        logger.info(f"Loaded {len(df)} transactions")
        logger.info(f"Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")
        
        return df
    
    def explore_data(self, df: pd.DataFrame) -> dict:
        """Generate exploratory statistics about the dataset."""
        stats = {
            "total_transactions": len(df),
            "fraud_count": int(df['Class'].sum()),
            "legitimate_count": int((df['Class'] == 0).sum()),
            "fraud_percentage": float(df['Class'].mean() * 100),
            "features": list(df.columns),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        }
        
        logger.info(f"Dataset Statistics:")
        logger.info(f"  - Total transactions: {stats['total_transactions']}")
        logger.info(f"  - Fraud cases: {stats['fraud_count']} ({stats['fraud_percentage']:.4f}%)")
        logger.info(f"  - Legitimate cases: {stats['legitimate_count']}")
        logger.info(f"  - Missing values: {stats['missing_values']}")
        
        return stats
    
    def preprocess_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess features - scale Amount and Time columns.
        V1-V28 are already PCA transformed.
        """
        df_processed = df.copy()
        
        # Scale 'Amount' and 'Time' columns (V1-V28 are already scaled via PCA)
        df_processed['Amount_scaled'] = self.scaler.fit_transform(
            df_processed[['Amount']]
        )
        df_processed['Time_scaled'] = StandardScaler().fit_transform(
            df_processed[['Time']]
        )
        
        # Drop original Amount, Time and target column
        self.feature_columns = ['Time_scaled', 'Amount_scaled'] + \
                               [f'V{i}' for i in range(1, 29)]
        
        X = df_processed[self.feature_columns].values
        y = df_processed['Class'].values
        
        logger.info(f"Feature matrix shape: {X.shape}")
        
        return X, y
    
    def split_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and test sets with stratification."""
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y  # Maintain class distribution
        )
        
        logger.info(f"Training set: {len(X_train)} samples")
        logger.info(f"Test set: {len(X_test)} samples")
        logger.info(f"Training fraud ratio: {y_train.mean()*100:.4f}%")
        logger.info(f"Test fraud ratio: {y_test.mean()*100:.4f}%")
        
        return X_train, X_test, y_train, y_test
    
    def apply_smote(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        sampling_strategy: float = 0.5,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply SMOTE to handle class imbalance.
        
        Args:
            X_train: Training features
            y_train: Training labels
            sampling_strategy: Ratio of minority to majority class after resampling
            random_state: Random seed for reproducibility
        
        Returns:
            Resampled X_train and y_train
        """
        logger.info("Applying SMOTE for class imbalance...")
        logger.info(f"Before SMOTE - Class distribution: {np.bincount(y_train)}")
        
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )
        
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
        logger.info(f"After SMOTE - Class distribution: {np.bincount(y_resampled)}")
        logger.info(f"Resampled training set size: {len(X_resampled)}")
        
        return X_resampled, y_resampled
    
    def compute_class_weights(self, y: np.ndarray) -> dict:
        """
        Compute class weights for handling imbalanced data.
        Alternative to SMOTE - can be passed to sklearn classifiers.
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y
        )
        
        class_weights = dict(zip(classes, weights))
        logger.info(f"Computed class weights: {class_weights}")
        
        return class_weights
    
    def save_preprocessor(self, path: str = "models/v1/preprocessor.pkl"):
        """Save the fitted scaler and feature columns."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        preprocessor_data = {
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        
        joblib.dump(preprocessor_data, path)
        logger.info(f"Preprocessor saved to {path}")
    
    @classmethod
    def load_preprocessor(cls, path: str = "models/v1/preprocessor.pkl"):
        """Load a saved preprocessor."""
        preprocessor_data = joblib.load(path)
        
        instance = cls()
        instance.scaler = preprocessor_data['scaler']
        instance.feature_columns = preprocessor_data['feature_columns']
        
        logger.info(f"Preprocessor loaded from {path}")
        return instance
    
    def prepare_single_transaction(self, transaction: dict) -> np.ndarray:
        """
        Prepare a single transaction for prediction.
        
        Args:
            transaction: Dictionary with transaction features
        
        Returns:
            Numpy array ready for model prediction
        """
        # Create dataframe from single transaction
        df = pd.DataFrame([transaction])
        
        # Scale Amount and Time
        df['Amount_scaled'] = self.scaler.transform(df[['Amount']])
        df['Time_scaled'] = (df['Time'] - df['Time'].mean()) / df['Time'].std()
        
        # Extract features in correct order
        features = df[self.feature_columns].values
        
        return features


def run_preprocessing_pipeline(
    data_path: str = "data/creditcard.csv",
    use_smote: bool = True,
    test_size: float = 0.2,
    save_path: str = "models/v1/"
) -> dict:
    """
    Run the complete preprocessing pipeline.
    
    Returns:
        Dictionary containing all processed data and metadata
    """
    # Initialize preprocessor
    preprocessor = FraudDataPreprocessor(data_path)
    
    # Load and explore data
    df = preprocessor.load_data()
    stats = preprocessor.explore_data(df)
    
    # Preprocess features
    X, y = preprocessor.preprocess_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size)
    
    # Compute class weights (useful for models that support it)
    class_weights = preprocessor.compute_class_weights(y_train)
    
    # Apply SMOTE if requested
    if use_smote:
        X_train_resampled, y_train_resampled = preprocessor.apply_smote(X_train, y_train)
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
    
    # Save preprocessor
    preprocessor.save_preprocessor(os.path.join(save_path, "preprocessor.pkl"))
    
    # Save processed data
    processed_data = {
        'X_train': X_train_resampled,
        'X_test': X_test,
        'y_train': y_train_resampled,
        'y_test': y_test,
        'X_train_original': X_train,
        'y_train_original': y_train,
        'class_weights': class_weights,
        'feature_columns': preprocessor.feature_columns,
        'stats': stats
    }
    
    # Save to disk
    joblib.dump(processed_data, os.path.join(save_path, "processed_data.pkl"))
    logger.info(f"Processed data saved to {save_path}")
    
    return processed_data


if __name__ == "__main__":
    # Run preprocessing pipeline
    processed_data = run_preprocessing_pipeline(
        data_path="data/creditcard.csv",
        use_smote=True
    )
    
    print("\n" + "="*50)
    print("Preprocessing Complete!")
    print("="*50)
    print(f"Training samples: {len(processed_data['X_train'])}")
    print(f"Test samples: {len(processed_data['X_test'])}")
    print(f"Features: {len(processed_data['feature_columns'])}")
