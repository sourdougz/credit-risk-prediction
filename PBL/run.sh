#!/usr/bin/env bash
# AI-Based Credit Risk Evaluation System
# One-Click Launch & Execution Script

set -e

echo "======================================================================"
echo "🏦 AI-Based Credit Risk Evaluation System (Multi-Agent Architecture)"
echo "======================================================================"

cd "$(dirname "$0")"

export MPLCONFIGDIR=/tmp/matplotlib
mkdir -p /tmp/matplotlib

# Step 1: Check Python environment
echo "🔍 Checking Python environment..."
python3 --version

# Step 2: Verify or generate dataset
if [ ! -f "data/credit_risk_data.csv" ]; then
    echo "📊 Generating synthetic credit risk dataset (15,000 records)..."
    python3 data/generate_dataset.py
else
    echo "✅ Dataset found at data/credit_risk_data.csv"
fi

# Step 3: Check or train ML models
if [ ! -f "models/saved_models/xgboost.joblib" ] || [ ! -f "models/metrics.json" ]; then
    echo "🧠 Training and benchmarking ML models (Logistic Regression, Random Forest, XGBoost)..."
    python3 models/train.py
else
    echo "✅ Trained models and metrics found in models/saved_models/"
fi

# Step 4: Run Automated Tests
echo "🧪 Running Automated Multi-Agent Pipeline Test Suite..."
python3 tests/run_tests.py

echo ""
echo "======================================================================"
echo "🚀 Multi-Agent System is fully initialized and verified!"
echo "Choose an option to launch:"
echo "  1) Launch HTML/CSS/JavaScript Loan Officer Dashboard"
echo "  2) Launch FastAPI Backend REST Server (includes frontend)"
echo "======================================================================"

case "$1" in
    api)
        echo "Starting the web app and API on http://localhost:8000..."
        python3 -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
        ;;
    dashboard)
        echo "Starting the web app on http://localhost:8000..."
        python3 -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
        ;;
    *)
        echo "Starting the web app on http://localhost:8000..."
        python3 -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
        ;;
esac
