# Real-Time Fraud Detection System
## A Machine Learning-Based Credit Card Fraud Detection with MLOps Pipeline

---

**Course:** Semester 4 Project  
**Date:** January 14, 2026  
**Technology Stack:** Python, FastAPI, Docker, XGBoost, Scikit-learn

---

## 1. Introduction

### 1.1 Problem Statement

Credit card fraud is a significant concern in the financial industry, causing billions of dollars in losses annually. With the increasing volume of electronic transactions, manual detection of fraudulent activities has become impractical. This project addresses the need for an automated, real-time fraud detection system capable of analyzing transactions and identifying potentially fraudulent activities with high accuracy.

### 1.2 Project Objectives

The primary objectives of this project are:

1. Develop a machine learning model capable of detecting fraudulent credit card transactions
2. Create a REST API for real-time fraud prediction
3. Implement a containerized deployment using Docker for scalability
4. Build a lightweight MLOps pipeline for model training, evaluation, and deployment

### 1.3 Scope

This system processes credit card transaction data containing anonymized features (V1-V28 from PCA transformation), transaction amount, and time. The system provides real-time predictions through a REST API, classifying transactions as either "legitimate" or "fraud."

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FRAUD DETECTION SYSTEM                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │   Training  │    │    Model    │    │   REST API  │         │
│  │   Pipeline  │───▶│   Storage   │───▶│   (FastAPI) │         │
│  └─────────────┘    └─────────────┘    └─────────────┘         │
│        │                                      │                 │
│        ▼                                      ▼                 │
│  ┌─────────────┐                      ┌─────────────┐          │
│  │ Evaluation  │                      │   Docker    │          │
│  │   Reports   │                      │  Container  │          │
│  └─────────────┘                      └─────────────┘          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Component Description

| Component | Technology | Purpose |
|-----------|------------|---------|
| Data Preprocessing | Pandas, NumPy, SMOTE | Data cleaning, feature scaling, class balancing |
| Model Training | Scikit-learn, XGBoost | Training multiple ML algorithms |
| Model Evaluation | Custom metrics module | Performance assessment and comparison |
| REST API | FastAPI, Uvicorn | Real-time prediction service |
| Containerization | Docker, Docker Compose | Deployment and orchestration |

### 2.3 Project Structure

```
fraud-detection-mlops/
├── api/
│   └── app.py              # FastAPI application
├── training/
│   ├── train.py            # Main training pipeline
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── predict.py
│   └── retrain.py
├── models/v1/
│   ├── model.pkl           # Trained XGBoost model
│   ├── preprocessor.pkl    # Feature scaler
│   └── metadata.json       # Model metrics
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.train
│   └── docker-compose.yml
├── data/
│   └── creditcard.csv      # Dataset (284,807 transactions)
└── tests/
    └── test_api.py
```

---

## 3. Methodology

### 3.1 Dataset Description

The dataset used is the **Credit Card Fraud Detection dataset** containing transactions made by European cardholders in September 2013. 

| Attribute | Description |
|-----------|-------------|
| Total Transactions | 284,807 |
| Fraud Cases | 492 (0.17%) |
| Legitimate Cases | 284,315 (99.83%) |
| Features | 30 (V1-V28 from PCA, Time, Amount) |
| Target Variable | Class (0 = Legitimate, 1 = Fraud) |

The dataset is highly imbalanced, with fraud cases representing only 0.17% of all transactions.

### 3.2 Data Preprocessing

The preprocessing pipeline includes:

1. **Data Loading & Validation:** Checking for missing values and data integrity
2. **Feature Scaling:** StandardScaler applied to Amount and Time features
3. **Train-Test Split:** 80% training, 20% testing with stratified sampling
4. **Class Imbalance Handling:** SMOTE (Synthetic Minority Over-sampling Technique) applied to training data

### 3.3 Machine Learning Models

Three classification algorithms were evaluated:

| Model | Description |
|-------|-------------|
| **Logistic Regression** | Linear classifier with L2 regularization |
| **Random Forest** | Ensemble of 100 decision trees |
| **XGBoost** | Gradient boosting with optimized hyperparameters |

### 3.4 Model Selection Criteria

Models were evaluated using multiple metrics suitable for imbalanced datasets:

- **Accuracy:** Overall correctness
- **Precision:** Ratio of true frauds among predicted frauds
- **Recall:** Ratio of detected frauds among actual frauds
- **F1-Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area under the ROC curve

---

## 4. Results and Analysis

### 4.1 Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Training Time |
|-------|----------|-----------|--------|----------|---------|---------------|
| XGBoost | **97.74%** | 6.37% | **88.78%** | **11.89%** | **97.66%** | 1.76s |
| Logistic Regression | 59.33% | 0.41% | 97.96% | 0.82% | 97.39% | 2.22s |
| Random Forest | 51.57% | 0.34% | 95.92% | 0.68% | 94.07% | 21.77s |

### 4.2 Best Model: XGBoost

The **XGBoost classifier** was selected as the best model based on the following metrics:

- **Accuracy:** 97.74% - Correctly classifies 97.74% of all transactions
- **Recall:** 88.78% - Detects 88.78% of all fraudulent transactions
- **ROC-AUC:** 97.66% - Excellent discrimination between classes
- **F1-Score:** 11.89% - Best balance among evaluated models

### 4.3 Confusion Matrix Analysis

```
                    Predicted
                 Legitimate  Fraud
Actual Legitimate   55,586   1,278
       Fraud            11      87
```

- **True Positives (TP):** 87 - Correctly identified fraud cases
- **True Negatives (TN):** 55,586 - Correctly identified legitimate cases
- **False Positives (FP):** 1,278 - Legitimate transactions flagged as fraud
- **False Negatives (FN):** 11 - Missed fraud cases

### 4.4 Key Findings

1. **High Recall is Critical:** In fraud detection, missing a fraud (False Negative) is more costly than flagging a legitimate transaction (False Positive). The model achieves 88.78% recall.

2. **Class Imbalance Impact:** The extreme class imbalance (0.17% fraud) affects precision metrics but SMOTE helps improve model learning.

3. **XGBoost Superiority:** XGBoost outperforms other models due to its gradient boosting mechanism and ability to handle imbalanced data.

---

## 5. API Implementation

### 5.1 REST API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check and model status |
| `/model/info` | GET | Model metadata and metrics |
| `/predict` | POST | Single transaction prediction |
| `/predict/batch` | POST | Batch prediction for multiple transactions |
| `/model/reload` | POST | Hot-reload model after retraining |

### 5.2 API Response Example

**Request:**
```json
POST /predict
{
  "Time": 0,
  "V1": -2.31, "V2": 1.95, ..., "V28": 0.08,
  "Amount": 0.76
}
```

**Response:**
```json
{
  "prediction": "fraud",
  "confidence": 1.0,
  "fraud_probability": 1.0,
  "timestamp": "2026-01-14T02:26:36",
  "model_version": "v1"
}
```

### 5.3 Docker Deployment

The system is containerized using Docker for easy deployment:

```bash
# Build and start the API
docker compose up api -d

# Check container status
docker ps

# View logs
docker logs fraud-api
```

---

## 6. Conclusion

### 6.1 Achievements

1. **Successfully built** a real-time fraud detection system with 97.74% accuracy
2. **Implemented** a complete ML pipeline including preprocessing, training, and evaluation
3. **Deployed** the model via REST API using FastAPI framework
4. **Containerized** the application using Docker for production deployment
5. **Achieved** 88.78% recall, detecting nearly 9 out of 10 fraudulent transactions

### 6.2 Limitations

1. **Dataset Age:** The dataset is from 2013 and may not reflect current fraud patterns
2. **Feature Anonymization:** PCA-transformed features limit interpretability
3. **Precision Trade-off:** High recall comes at the cost of lower precision (more false positives)

### 6.3 Future Enhancements

1. **Real-time Monitoring:** Add Prometheus/Grafana for API monitoring
2. **Model Versioning:** Implement MLflow for experiment tracking
3. **Automated Retraining:** Schedule periodic model updates with new data
4. **A/B Testing:** Compare multiple models in production
5. **Feature Engineering:** Explore additional features for improved precision

---

## 7. References

1. Credit Card Fraud Detection Dataset - Kaggle
2. FastAPI Documentation - https://fastapi.tiangolo.com/
3. XGBoost Documentation - https://xgboost.readthedocs.io/
4. Docker Documentation - https://docs.docker.com/
5. Scikit-learn: Machine Learning in Python - https://scikit-learn.org/

---

## Appendix A: Technology Stack

| Category | Technology | Version |
|----------|------------|---------|
| Programming Language | Python | 3.10 |
| ML Framework | Scikit-learn | 1.7.2 |
| Gradient Boosting | XGBoost | 3.1.3 |
| API Framework | FastAPI | 0.128.0 |
| Data Processing | Pandas | 2.3.3 |
| Numerical Computing | NumPy | 2.2.6 |
| Class Balancing | Imbalanced-learn | 0.14.1 |
| Containerization | Docker | Latest |

## Appendix B: How to Run

```bash
# 1. Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python training/train.py

# 4. Start API locally
uvicorn api.app:app --host 127.0.0.1 --port 8000

# 5. Or run with Docker
cd docker
docker compose up api -d
```

---

*Report Generated: January 14, 2026*
