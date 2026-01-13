# 🔐 Real-Time Fraud Detection System

A production-ready **Machine Learning system** for detecting credit card fraud in real-time, featuring model training, REST API deployment, and MLOps best practices.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-green.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)
![MLOps](https://img.shields.io/badge/MLOps-Enabled-orange.svg)

Local Development:
.\venv\Scripts\Activate.ps1
uvicorn api.app:app --host 127.0.0.1 --port 8000

Docker Production:
cd docker
docker compose up api -d          # Start API
docker compose up api --build -d  # Rebuild and start
docker compose down               # Stop

Test Prediction:
$body = '{"Time":0,"V1":-1.36,"V2":-0.07,...,"Amount":149.62}'
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -Body $body -ContentType "application/json"
---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Architecture](#-architecture)
- [ML Pipeline](#-ml-pipeline)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Deployment](#-deployment)
- [API Reference](#-api-reference)
- [Model Performance](#-model-performance)
- [MLOps Features](#-mlops-features)

---

## 🎯 Problem Statement

Credit card fraud is a significant issue in the financial industry, causing billions in losses annually. This project addresses the challenge of **detecting fraudulent transactions in real-time** using machine learning.

### Key Challenges Addressed:
- **Extreme Class Imbalance**: Only ~0.17% of transactions are fraudulent
- **Real-time Inference**: Predictions needed within milliseconds
- **High Precision Requirement**: Minimize false positives to avoid customer friction
- **Model Versioning**: Track and deploy model updates safely

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FRAUD DETECTION SYSTEM                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐   │
│   │    DATA      │     │   TRAINING   │     │    MODEL     │   │
│   │    LAYER     │────▶│    LAYER     │────▶│   STORAGE    │   │
│   │              │     │              │     │              │   │
│   │ • Load CSV   │     │ • Preprocess │     │ • Versioned  │   │
│   │ • Validate   │     │ • Train      │     │ • Metadata   │   │
│   │ • Split      │     │ • Evaluate   │     │ • Artifacts  │   │
│   └──────────────┘     └──────────────┘     └──────────────┘   │
│                                                     │           │
│                                                     ▼           │
│   ┌──────────────┐     ┌──────────────┐     ┌──────────────┐   │
│   │   CLIENT     │     │   FastAPI    │     │   INFERENCE  │   │
│   │              │────▶│    SERVER    │────▶│    ENGINE    │   │
│   │              │     │              │     │              │   │
│   │ • REST API   │     │ • /predict   │     │ • Load Model │   │
│   │ • Batch      │     │ • /health    │     │ • Predict    │   │
│   │ • Webhook    │     │ • /model     │     │ • Confidence │   │
│   └──────────────┘     └──────────────┘     └──────────────┘   │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │                      DOCKER                              │   │
│   │  • Training Container  • API Container  • Compose        │   │
│   └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔬 ML Pipeline

### Data Processing
```
Raw Data ──▶ Validation ──▶ Feature Engineering ──▶ SMOTE ──▶ Split
   │              │                 │                  │         │
   └── 284K txns  └── Missing vals  └── Scale Amount   └── 50%   └── 80/20
                                        Scale Time      Minority
```

### Model Training
```
┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
│    Logistic     │   │   Random        │   │    XGBoost      │
│   Regression    │   │   Forest        │   │                 │
│   (Baseline)    │   │                 │   │   (Best)        │
└────────┬────────┘   └────────┬────────┘   └────────┬────────┘
         │                     │                     │
         └──────────┬──────────┴──────────┬──────────┘
                    │                     │
                    ▼                     ▼
             ┌──────────────┐      ┌──────────────┐
             │   Compare    │      │    Save      │
             │   Metrics    │──────│  Best Model  │
             └──────────────┘      └──────────────┘
```

### Evaluation Metrics
- **Precision**: Minimize false alarms
- **Recall**: Catch all fraud cases
- **F1-Score**: Balance precision and recall
- **ROC-AUC**: Overall model discrimination

---

## 📁 Project Structure

```
fraud-detection-mlops/
│
├── 📂 data/
│   └── creditcard.csv          # Dataset (download from Kaggle)
│
├── 📂 training/
│   ├── data_preprocessing.py   # Data loading, SMOTE, scaling
│   ├── train.py                # Model training pipeline
│   ├── evaluate.py             # Metrics & visualization
│   ├── predict.py              # Prediction utilities
│   └── retrain.py              # Retraining automation
│
├── 📂 models/
│   └── v1/
│       ├── model.pkl           # Trained model
│       ├── preprocessor.pkl    # Fitted scaler
│       ├── metadata.json       # Model metadata
│       └── processed_data.pkl  # Processed dataset
│
├── 📂 api/
│   └── app.py                  # FastAPI application
│
├── 📂 docker/
│   ├── Dockerfile.train        # Training container
│   ├── Dockerfile.api          # API container
│   └── docker-compose.yml      # Orchestration
│
├── requirements.txt            # Python dependencies
├── .env.example                # Environment template
└── README.md                   # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose (optional)
- Credit Card Fraud Dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

### 1️⃣ Clone & Setup

```bash
# Clone repository
cd fraud-detection-mlops

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2️⃣ Download Dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the `data/` folder.

### 3️⃣ Train Model

```bash
cd training
python train.py
```

### 4️⃣ Start API

```bash
cd api
python app.py
# or
uvicorn app:app --reload
```

### 5️⃣ Test Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"Time": 0, "V1": -1.36, "V2": -0.07, ...., "Amount": 149.62}'
```

---

## 🐳 Deployment

### Docker One-Command Startup

```bash
cd docker

# Start API service
docker compose up api

# Run training
docker compose --profile training up training

# Run retraining
docker compose --profile retrain up retrain

# Development mode with hot reload
docker compose --profile dev up api-dev
```

### Production Deployment

```bash
# Build images
docker compose build

# Start in detached mode
docker compose up -d api

# View logs
docker compose logs -f api

# Stop services
docker compose down
```

---

## 📡 API Reference

### Base URL
```
http://localhost:8000
```

### Endpoints

#### Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "v1",
  "timestamp": "2026-01-14T10:30:00"
}
```

#### Single Prediction
```http
POST /predict
```
**Request:**
```json
{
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
```
**Response:**
```json
{
  "prediction": "legitimate",
  "confidence": 0.9847,
  "fraud_probability": 0.0153,
  "timestamp": "2026-01-14T10:30:00",
  "model_version": "v1"
}
```

#### Batch Prediction
```http
POST /predict/batch
```
**Request:**
```json
{
  "transactions": [
    {"Time": 0, "V1": -1.36, ..., "Amount": 149.62},
    {"Time": 100, "V1": 1.19, ..., "Amount": 2.69}
  ]
}
```
**Response:**
```json
{
  "predictions": [...],
  "total_transactions": 2,
  "fraud_count": 0,
  "legitimate_count": 2
}
```

#### Model Info
```http
GET /model/info
```

#### Reload Model
```http
POST /model/reload
```

### Interactive API Docs
Visit `http://localhost:8000/docs` for Swagger UI documentation.

---

## 📊 Model Performance

### Expected Metrics (on test set)

| Model | Precision | Recall | F1-Score | ROC-AUC |
|-------|-----------|--------|----------|---------|
| Logistic Regression | ~0.85 | ~0.62 | ~0.72 | ~0.97 |
| Random Forest | ~0.93 | ~0.76 | ~0.84 | ~0.98 |
| **XGBoost** | **~0.95** | **~0.82** | **~0.88** | **~0.99** |

### Class Imbalance Handling
- **SMOTE**: Synthetic Minority Over-sampling Technique
- **Class Weights**: Balanced weighting in model training
- **Stratified Splits**: Maintain class distribution

---

## 🔄 MLOps Features

### Model Versioning
```
models/
├── v1/           # Production model
├── v2/           # New trained model
└── backups/      # Automatic backups
```

### Retraining Pipeline
```bash
# Manual retrain
python training/retrain.py

# Auto-deploy if improved
python training/retrain.py --auto-deploy

# Scheduled retraining (every 24 hours)
python training/retrain.py --schedule 24
```

### Model Comparison
- Automatic comparison with previous version
- Metrics-based deployment recommendation
- Rollback capability with backups

---

## 🎤 Interview Talking Points

> "I built an **end-to-end fraud detection system** where I trained ML models on highly imbalanced transaction data (284K+ transactions, only 0.17% fraud). I evaluated models using **precision-recall tradeoffs** critical for fraud detection, and deployed the best model as a **real-time REST API using FastAPI**. The system includes **Docker containerization** and a **lightweight MLOps pipeline** with model versioning and automated retraining capabilities."

### Key Technical Highlights:
- ✅ **Class Imbalance**: SMOTE + class weights
- ✅ **Multiple Models**: Logistic Regression, Random Forest, XGBoost
- ✅ **Production API**: FastAPI with batch prediction
- ✅ **Containerization**: Docker Compose orchestration
- ✅ **MLOps**: Versioning, retraining, model comparison

---

## 📚 References

- [Kaggle Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [SMOTE Paper](https://arxiv.org/abs/1106.1813)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)

---

## 📄 License

MIT License - Feel free to use for learning and interviews!

---

**Built with ❤️ for ML interviews and real-world fraud detection**
