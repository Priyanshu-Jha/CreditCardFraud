"""
Model Prediction Module for Fraud Detection
Loads trained model and makes predictions
"""

import os
import json
import logging
from typing import Dict, List, Optional, Union
import numpy as np
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudPredictor:
    """
    Fraud Predictor class for loading and using trained models.
    """
    
    def __init__(
        self,
        model_path: str = "models/v1/model.pkl",
        preprocessor_path: str = "models/v1/preprocessor.pkl",
        metadata_path: str = "models/v1/metadata.json"
    ):
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.metadata_path = metadata_path
        
        self.model = None
        self.preprocessor = None
        self.metadata = None
        self.is_loaded = False
        
    def load(self) -> bool:
        """
        Load model, preprocessor, and metadata.
        
        Returns:
            True if successfully loaded, False otherwise
        """
        try:
            # Load model
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                logger.info(f"Model loaded from {self.model_path}")
            else:
                raise FileNotFoundError(f"Model not found at {self.model_path}")
            
            # Load preprocessor
            if os.path.exists(self.preprocessor_path):
                self.preprocessor = joblib.load(self.preprocessor_path)
                logger.info(f"Preprocessor loaded from {self.preprocessor_path}")
            else:
                logger.warning(f"Preprocessor not found at {self.preprocessor_path}")
                self.preprocessor = None
            
            # Load metadata
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                logger.info(f"Metadata loaded from {self.metadata_path}")
            else:
                self.metadata = {}
            
            self.is_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            self.is_loaded = False
            return False
    
    def prepare_features(self, transaction: Dict) -> np.ndarray:
        """
        Prepare transaction features for prediction.
        
        Args:
            transaction: Dictionary with transaction data
        
        Returns:
            Numpy array of features
        """
        # Scale Amount
        if self.preprocessor and 'scaler' in self.preprocessor:
            amount_scaled = self.preprocessor['scaler'].transform(
                [[transaction.get('Amount', 0)]]
            )[0][0]
        else:
            amount_scaled = transaction.get('Amount', 0)
        
        # Scale Time (simple normalization)
        time_scaled = transaction.get('Time', 0) / 3600  # Convert to hours
        
        # Build feature vector
        features = [time_scaled, amount_scaled]
        
        # Add V1-V28
        for i in range(1, 29):
            features.append(transaction.get(f'V{i}', 0))
        
        return np.array([features])
    
    def predict(self, transaction: Dict) -> Dict:
        """
        Make a prediction for a single transaction.
        
        Args:
            transaction: Dictionary with transaction features
        
        Returns:
            Dictionary with prediction results
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Prepare features
        features = self.prepare_features(transaction)
        
        # Get prediction
        prediction = self.model.predict(features)[0]
        
        # Get probability
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)[0]
            fraud_probability = float(probabilities[1])
            confidence = float(max(probabilities))
        else:
            fraud_probability = float(prediction)
            confidence = 1.0
        
        return {
            'prediction': 'fraud' if prediction == 1 else 'legitimate',
            'prediction_value': int(prediction),
            'fraud_probability': round(fraud_probability, 4),
            'confidence': round(confidence, 4),
            'model_version': self.metadata.get('model_version', 'unknown')
        }
    
    def predict_batch(self, transactions: List[Dict]) -> List[Dict]:
        """
        Make predictions for multiple transactions.
        
        Args:
            transactions: List of transaction dictionaries
        
        Returns:
            List of prediction results
        """
        results = []
        for transaction in transactions:
            try:
                result = self.predict(transaction)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting transaction: {str(e)}")
                results.append({
                    'prediction': 'error',
                    'error': str(e)
                })
        return results
    
    def predict_from_array(self, features: np.ndarray) -> Dict:
        """
        Make prediction from a numpy array of features.
        
        Args:
            features: Numpy array of shape (n_samples, n_features)
        
        Returns:
            Dictionary with predictions
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        predictions = self.model.predict(features)
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)
            fraud_probabilities = probabilities[:, 1]
        else:
            fraud_probabilities = predictions.astype(float)
        
        return {
            'predictions': predictions.tolist(),
            'fraud_probabilities': fraud_probabilities.tolist(),
            'fraud_count': int(predictions.sum()),
            'total_count': len(predictions)
        }
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        if not self.is_loaded:
            return {'status': 'not_loaded'}
        
        return {
            'status': 'loaded',
            'model_name': self.metadata.get('model_name', 'unknown'),
            'model_version': self.metadata.get('model_version', 'unknown'),
            'metrics': self.metadata.get('metrics', {}),
            'model_path': self.model_path
        }


def load_predictor(model_version: str = "v1") -> FraudPredictor:
    """
    Factory function to load a predictor for a specific model version.
    
    Args:
        model_version: Version of model to load
    
    Returns:
        Loaded FraudPredictor instance
    """
    predictor = FraudPredictor(
        model_path=f"models/{model_version}/model.pkl",
        preprocessor_path=f"models/{model_version}/preprocessor.pkl",
        metadata_path=f"models/{model_version}/metadata.json"
    )
    predictor.load()
    return predictor


if __name__ == "__main__":
    # Example usage
    import sys
    
    # Load predictor
    predictor = FraudPredictor()
    
    if predictor.load():
        print("Model loaded successfully!")
        print(f"Model info: {predictor.get_model_info()}")
        
        # Example transaction (legitimate)
        example_transaction = {
            "Time": 0,
            "V1": -1.3598071336738,
            "V2": -0.0727811733098497,
            "V3": 2.53634673796914,
            "V4": 1.37815522427443,
            "V5": -0.338320769942518,
            "V6": 0.462387777762292,
            "V7": 0.239598554061257,
            "V8": 0.0986979012610507,
            "V9": 0.363786969611213,
            "V10": 0.0907941719789316,
            "V11": -0.551599533260813,
            "V12": -0.617800855762348,
            "V13": -0.991389847235408,
            "V14": -0.311169353699879,
            "V15": 1.46817697209427,
            "V16": -0.470400525259478,
            "V17": 0.207971241929242,
            "V18": 0.0257905801985591,
            "V19": 0.403992960255733,
            "V20": 0.251412098239705,
            "V21": -0.018306777944153,
            "V22": 0.277837575558899,
            "V23": -0.110473910188767,
            "V24": 0.0669280749146731,
            "V25": 0.128539358273528,
            "V26": -0.189114843888824,
            "V27": 0.133558376740387,
            "V28": -0.0210530534538215,
            "Amount": 149.62
        }
        
        result = predictor.predict(example_transaction)
        print(f"\nPrediction result: {result}")
    else:
        print("Failed to load model. Make sure you've trained a model first.")
        print("Run: python training/train.py")
