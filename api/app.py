"""
FastAPI Inference Service for Fraud Detection
Real-time fraud prediction API
"""

import os
import sys
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

import numpy as np
import joblib
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model and preprocessor storage
model = None
preprocessor = None
model_metadata = None


class TransactionFeatures(BaseModel):
    """
    Input schema for transaction features.
    V1-V28 are PCA-transformed features from original data.
    """
    Time: float = Field(..., description="Seconds elapsed between this transaction and first transaction")
    V1: float = Field(..., description="PCA feature 1")
    V2: float = Field(..., description="PCA feature 2")
    V3: float = Field(..., description="PCA feature 3")
    V4: float = Field(..., description="PCA feature 4")
    V5: float = Field(..., description="PCA feature 5")
    V6: float = Field(..., description="PCA feature 6")
    V7: float = Field(..., description="PCA feature 7")
    V8: float = Field(..., description="PCA feature 8")
    V9: float = Field(..., description="PCA feature 9")
    V10: float = Field(..., description="PCA feature 10")
    V11: float = Field(..., description="PCA feature 11")
    V12: float = Field(..., description="PCA feature 12")
    V13: float = Field(..., description="PCA feature 13")
    V14: float = Field(..., description="PCA feature 14")
    V15: float = Field(..., description="PCA feature 15")
    V16: float = Field(..., description="PCA feature 16")
    V17: float = Field(..., description="PCA feature 17")
    V18: float = Field(..., description="PCA feature 18")
    V19: float = Field(..., description="PCA feature 19")
    V20: float = Field(..., description="PCA feature 20")
    V21: float = Field(..., description="PCA feature 21")
    V22: float = Field(..., description="PCA feature 22")
    V23: float = Field(..., description="PCA feature 23")
    V24: float = Field(..., description="PCA feature 24")
    V25: float = Field(..., description="PCA feature 25")
    V26: float = Field(..., description="PCA feature 26")
    V27: float = Field(..., description="PCA feature 27")
    V28: float = Field(..., description="PCA feature 28")
    Amount: float = Field(..., ge=0, description="Transaction amount")
    
    class Config:
        json_schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Response schema for fraud prediction."""
    prediction: str = Field(..., description="'fraud' or 'legitimate'")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence score")
    fraud_probability: float = Field(..., ge=0, le=1, description="Probability of fraud")
    timestamp: str = Field(..., description="Prediction timestamp")
    model_version: str = Field(..., description="Model version used")


class BatchTransactionRequest(BaseModel):
    """Request schema for batch predictions."""
    transactions: List[TransactionFeatures]


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: List[PredictionResponse]
    total_transactions: int
    fraud_count: int
    legitimate_count: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_version: Optional[str]
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_name: str
    model_version: str
    metrics: Dict[str, Any]
    loaded_at: str


def load_model_and_preprocessor(
    model_path: str = "models/v1/model.pkl",
    preprocessor_path: str = "models/v1/preprocessor.pkl",
    metadata_path: str = "models/v1/metadata.json"
):
    """Load the trained model and preprocessor."""
    global model, preprocessor, model_metadata
    
    try:
        # Load model
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
        else:
            logger.warning(f"Model not found at {model_path}")
            model = None
        
        # Load preprocessor
        if os.path.exists(preprocessor_path):
            preprocessor_data = joblib.load(preprocessor_path)
            preprocessor = preprocessor_data
            logger.info(f"Preprocessor loaded from {preprocessor_path}")
        else:
            logger.warning(f"Preprocessor not found at {preprocessor_path}")
            preprocessor = None
        
        # Load metadata
        if os.path.exists(metadata_path):
            import json
            with open(metadata_path, 'r') as f:
                model_metadata = json.load(f)
            logger.info(f"Metadata loaded from {metadata_path}")
        else:
            model_metadata = {"model_version": "v1", "model_name": "unknown"}
            
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for loading model on startup."""
    # Startup
    logger.info("Starting Fraud Detection API...")
    
    # Determine paths based on environment
    model_path = os.getenv("MODEL_PATH", "models/v1/model.pkl")
    preprocessor_path = os.getenv("PREPROCESSOR_PATH", "models/v1/preprocessor.pkl")
    metadata_path = os.getenv("METADATA_PATH", "models/v1/metadata.json")
    
    try:
        load_model_and_preprocessor(model_path, preprocessor_path, metadata_path)
    except Exception as e:
        logger.warning(f"Could not load model on startup: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Fraud Detection API...")


# Create FastAPI app
app = FastAPI(
    title="Fraud Detection API",
    description="""
    Real-time credit card fraud detection API.
    
    ## Features
    - Single transaction prediction
    - Batch prediction support
    - Model information endpoint
    - Health checks
    
    ## Model Information
    The model is trained on credit card transaction data and can detect 
    fraudulent transactions with high accuracy.
    """,
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def prepare_features(transaction: TransactionFeatures) -> np.ndarray:
    """
    Prepare transaction features for prediction.
    """
    # Extract features in the correct order
    feature_dict = transaction.model_dump()
    
    # Scale Amount using the saved scaler
    if preprocessor and 'scaler' in preprocessor:
        amount_scaled = preprocessor['scaler'].transform([[feature_dict['Amount']]])[0][0]
    else:
        amount_scaled = feature_dict['Amount']
    
    # Time scaling (simple standardization)
    time_scaled = feature_dict['Time'] / 3600  # Convert to hours
    
    # Build feature vector in correct order
    features = [time_scaled, amount_scaled]
    
    # Add V1-V28
    for i in range(1, 29):
        features.append(feature_dict[f'V{i}'])
    
    return np.array([features])


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        model_version=model_metadata.get("model_version") if model_metadata else None,
        timestamp=datetime.now().isoformat()
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    return ModelInfoResponse(
        model_name=model_metadata.get("model_name", "unknown"),
        model_version=model_metadata.get("model_version", "unknown"),
        metrics=model_metadata.get("metrics", {}),
        loaded_at=datetime.now().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_fraud(transaction: TransactionFeatures):
    """
    Predict if a transaction is fraudulent.
    
    - **Input**: Transaction features (V1-V28, Amount, Time)
    - **Output**: Prediction (fraud/legitimate) with confidence score
    """
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please ensure the model is trained and available."
        )
    
    try:
        # Prepare features
        features = prepare_features(transaction)
        
        # Get prediction
        prediction = model.predict(features)[0]
        
        # Get probability
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features)[0]
            fraud_prob = float(probabilities[1])
            confidence = float(max(probabilities))
        else:
            fraud_prob = float(prediction)
            confidence = 1.0
        
        return PredictionResponse(
            prediction="fraud" if prediction == 1 else "legitimate",
            confidence=round(confidence, 4),
            fraud_probability=round(fraud_prob, 4),
            timestamp=datetime.now().isoformat(),
            model_version=model_metadata.get("model_version", "unknown")
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchTransactionRequest):
    """
    Predict fraud for multiple transactions.
    
    - **Input**: List of transactions
    - **Output**: List of predictions with summary statistics
    """
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    predictions = []
    fraud_count = 0
    
    for transaction in request.transactions:
        try:
            features = prepare_features(transaction)
            prediction = model.predict(features)[0]
            
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(features)[0]
                fraud_prob = float(probabilities[1])
                confidence = float(max(probabilities))
            else:
                fraud_prob = float(prediction)
                confidence = 1.0
            
            pred_label = "fraud" if prediction == 1 else "legitimate"
            if prediction == 1:
                fraud_count += 1
            
            predictions.append(PredictionResponse(
                prediction=pred_label,
                confidence=round(confidence, 4),
                fraud_probability=round(fraud_prob, 4),
                timestamp=datetime.now().isoformat(),
                model_version=model_metadata.get("model_version", "unknown")
            ))
            
        except Exception as e:
            logger.error(f"Error processing transaction: {str(e)}")
            continue
    
    return BatchPredictionResponse(
        predictions=predictions,
        total_transactions=len(request.transactions),
        fraud_count=fraud_count,
        legitimate_count=len(predictions) - fraud_count
    )


@app.post("/model/reload", tags=["Model"])
async def reload_model(
    model_path: str = "models/v1/model.pkl",
    preprocessor_path: str = "models/v1/preprocessor.pkl"
):
    """Reload the model from disk (useful after retraining)."""
    try:
        load_model_and_preprocessor(model_path, preprocessor_path)
        return {
            "status": "success",
            "message": "Model reloaded successfully",
            "model_version": model_metadata.get("model_version") if model_metadata else "unknown"
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to reload model: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    
    # Get port from environment or default to 8000
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )
